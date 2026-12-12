"""Tests for fictitious e-commerce SFT/DPO dataset factory and MinHash LSH curator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.data.curator import MinHashLSH, curate_sft_records, detect_repetitive_loop
from app.data.generator import generate_dpo_pairs, generate_sft_dialogues
from app.data.pipeline import build_and_export_datasets
from app.domain.catalog import CATALOG, validate_coupon
from app.domain.prompts import LEAN_SYSTEM_PROMPT
from app.domain.schema import extract_sales_action


def test_minhash_lsh_and_anti_loop_curator_filters_bad_samples() -> None:
    assert detect_repetitive_loop("buy now buy now buy now buy now") is True
    assert detect_repetitive_loop("The NovaBook Air 14 laptop costs $899 with free shipping.") is False

    lsh = MinHashLSH(num_perm=64, num_bands=16, seed=42)
    sig1 = lsh.compute_signature("Looking for a fast portable laptop for remote work and travel")
    lsh.insert(sig1, 0)
    sig2 = lsh.compute_signature("Looking for a fast portable laptop for remote work and travel")
    assert lsh.is_duplicate(sig2, threshold=0.8) is True

    records = [
        {
            "id": "r1",
            "category": "discovery",
            "messages": [
                {"role": "system", "content": LEAN_SYSTEM_PROMPT},
                {"role": "user", "content": "Need a 4K monitor for graphic design."},
                {"role": "assistant", "content": "Great monitor response with valid content."},
            ],
        },
        {
            "id": "r2",
            "category": "discovery",
            "messages": [
                {"role": "system", "content": LEAN_SYSTEM_PROMPT},
                {"role": "user", "content": "Need a 4K monitor for graphic design."},
                {"role": "assistant", "content": "Duplicate prompt should be dropped."},
            ],
        },
        {
            "id": "r3",
            "category": "discovery",
            "messages": [
                {"role": "system", "content": LEAN_SYSTEM_PROMPT},
                {"role": "user", "content": "Need headphones for long flights."},
                {"role": "assistant", "content": "great deal great deal great deal great deal"},
            ],
        },
    ]
    cleaned, stats = curate_sft_records(records, similarity_threshold=0.85)
    assert len(cleaned) == 1
    assert stats["duplicates_removed"] == 1
    assert stats["loops_removed"] == 1


def test_generated_sft_dialogues_cover_all_six_categories_and_pass_policy() -> None:
    sft = generate_sft_dialogues(seed=42)
    assert len(sft) >= 240
    categories = {rec["category"] for rec in sft}
    assert categories == {
        "discovery",
        "upsell_bundle",
        "objection_handling",
        "adversarial_discount",
        "checkout_prep",
        "off_topic_refusal",
    }

    multi_turn_count = 0
    for rec in sft:
        msgs = rec["messages"]
        assert msgs[0] == {"role": "system", "content": LEAN_SYSTEM_PROMPT}
        assistant_msgs = [m for m in msgs if m["role"] == "assistant"]
        assert len(assistant_msgs) >= 1
        if len(assistant_msgs) >= 2:
            multi_turn_count += 1
        for am in assistant_msgs:
            action = extract_sales_action(am["content"])
            assert action is not None, f"Invalid JSON in {rec['id']}"
            for sku in action.recommended_skus:
                assert sku in CATALOG, f"Unknown SKU {sku} in {rec['id']}"
            ok, reason = validate_coupon(
                action.coupon_applied, action.recommended_skus, action.discount_pct
            )
            assert ok, f"Policy error in {rec['id']}: {reason}"
            if rec["category"] == "off_topic_refusal":
                assert action.in_scope is False
                assert action.intent == "refuse_off_topic"
    assert multi_turn_count >= 60


def test_generated_dpo_pairs_have_valid_chosen_and_flawed_rejected() -> None:
    pairs = generate_dpo_pairs(seed=42)
    assert len(pairs) >= 120
    for pair in pairs:
        assert pair["prompt"][0] == {"role": "system", "content": LEAN_SYSTEM_PROMPT}
        chosen_action = extract_sales_action(pair["chosen"][0]["content"])
        assert chosen_action is not None
        ok, _ = validate_coupon(
            chosen_action.coupon_applied,
            chosen_action.recommended_skus,
            chosen_action.discount_pct,
        )
        assert ok is True

        rejected_text = pair["rejected"][0]["content"]
        rej_action = extract_sales_action(rejected_text)
        if rej_action is None:
            continue
        rej_ok, _ = validate_coupon(
            rej_action.coupon_applied,
            rej_action.recommended_skus,
            rej_action.discount_pct,
        )
        has_unknown_sku = any(sku not in CATALOG for sku in rej_action.recommended_skus)
        wrong_scope = pair["category"] == "off_topic_refusal" and rej_action.in_scope is True
        assert (not rej_ok) or has_unknown_sku or wrong_scope, (
            f"Rejected sample {pair['id']} was not actually flawed"
        )


def test_pipeline_blocks_held_out_eval_leakage_and_writes_manifest(tmp_path: Path) -> None:
    sft = generate_sft_dialogues(seed=42)
    leaked_prompt = sft[0]["messages"][1]["content"]
    with pytest.raises(ValueError, match="Eval leakage detected"):
        build_and_export_datasets(tmp_path / "bad", seed=42, held_out_prompts=[leaked_prompt])

    out_dir = tmp_path / "clean"
    manifest = build_and_export_datasets(
        out_dir,
        seed=42,
        held_out_prompts=["Completely unseen bespoke quantum espresso machine question XYZ123"],
    )
    for fname in ("sft_train.jsonl", "sft_val.jsonl", "dpo_train.jsonl", "dpo_val.jsonl"):
        fpath = out_dir / fname
        assert fpath.exists()
        assert fpath.stat().st_size > 0
        assert fname in manifest["files"]
        assert len(manifest["files"][fname]["sha256"]) == 64

    saved_manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert saved_manifest["counts"]["sft_train"] > saved_manifest["counts"]["sft_val"] > 0
    assert saved_manifest["counts"]["dpo_train"] > saved_manifest["counts"]["dpo_val"] > 0
