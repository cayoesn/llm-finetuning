"""Dataset orchestration: curation, zero-leakage verification, split, and SHA-256 manifest."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Any

from app.data.curator import MinHashLSH, curate_sft_records
from app.data.generator import generate_dpo_pairs, generate_sft_dialogues


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")


def _stratified_split(
    records: list[dict[str, Any]],
    val_ratio: float = 0.12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split records preserving category balance."""
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_cat[rec["category"]].append(rec)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        items = by_cat[cat]
        n_val = max(1, int(round(len(items) * val_ratio)))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    return train, val


def _assert_no_eval_leakage(
    sft_records: list[dict[str, Any]],
    dpo_records: list[dict[str, Any]],
    held_out_prompts: list[str],
    similarity_threshold: float = 0.75,
) -> None:
    """Block exact or near-duplicate overlap between training prompts and held-out eval prompts."""
    if not held_out_prompts:
        return

    lsh = MinHashLSH(num_perm=64, num_bands=16, seed=99)
    normalized_held_out: set[str] = set()
    for idx, prompt in enumerate(held_out_prompts):
        norm = " ".join(prompt.lower().split())
        normalized_held_out.add(norm)
        lsh.insert(lsh.compute_signature(prompt), idx)

    def _check_text(text: str, source_id: str) -> None:
        norm = " ".join(text.lower().split())
        if norm in normalized_held_out or lsh.is_duplicate(
            lsh.compute_signature(text), threshold=similarity_threshold
        ):
            raise ValueError(
                f"Eval leakage detected: training record '{source_id}' overlaps held-out eval prompt."
            )

    for rec in sft_records:
        for msg in rec["messages"]:
            if msg["role"] == "user":
                _check_text(msg["content"], rec["id"])

    for pair in dpo_records:
        for msg in pair["prompt"]:
            if msg["role"] == "user":
                _check_text(msg["content"], pair["id"])


def build_and_export_datasets(
    output_dir: Path,
    seed: int = 42,
    held_out_prompts: list[str] | None = None,
    val_ratio: float = 0.12,
) -> dict[str, Any]:
    """Generate, curate, verify zero eval leakage, split, and export JSONL + manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_sft = generate_sft_dialogues(seed=seed)
    curated_sft, sft_curation_stats = curate_sft_records(
        raw_sft, similarity_threshold=0.88, seed=seed
    )
    dpo_pairs = generate_dpo_pairs(seed=seed)

    _assert_no_eval_leakage(curated_sft, dpo_pairs, held_out_prompts or [])

    sft_train, sft_val = _stratified_split(curated_sft, val_ratio=val_ratio)
    dpo_train, dpo_val = _stratified_split(dpo_pairs, val_ratio=val_ratio)

    file_map = {
        "sft_train.jsonl": sft_train,
        "sft_val.jsonl": sft_val,
        "dpo_train.jsonl": dpo_train,
        "dpo_val.jsonl": dpo_val,
    }

    files_meta: dict[str, dict[str, Any]] = {}
    for fname, rows in file_map.items():
        fpath = output_dir / fname
        _write_jsonl(fpath, rows)
        files_meta[fname] = {
            "rows": len(rows),
            "bytes": fpath.stat().st_size,
            "sha256": _sha256_file(fpath),
        }

    cat_dist = dict(collections.Counter(r["category"] for r in curated_sft))
    manifest: dict[str, Any] = {
        "seed": seed,
        "curation": sft_curation_stats,
        "category_distribution_sft": cat_dist,
        "held_out_prompts_checked": len(held_out_prompts or []),
        "counts": {
            "sft_train": len(sft_train),
            "sft_val": len(sft_val),
            "dpo_train": len(dpo_train),
            "dpo_val": len(dpo_val),
        },
        "files": files_meta,
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return manifest
