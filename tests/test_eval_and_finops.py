"""Tests for held-out multi-turn agentic evaluation harness, FinOps engine, and reporter."""

from __future__ import annotations

import json
from pathlib import Path

from app.data.pipeline import build_and_export_datasets
from app.domain.schema import SalesAction, format_sales_response
from app.eval.agentic_runner import ChatTelemetry, run_3arm_benchmark
from app.eval.finops import compute_finops_comparison
from app.eval.metrics import ArmMetrics, aggregate_arm_metrics, evaluate_turn
from app.eval.reporter import write_benchmark_reports
from app.eval.scenarios import HELD_OUT_SCENARIOS, get_held_out_prompts


def test_held_out_scenarios_cover_five_categories_and_have_zero_training_leakage(
    tmp_path: Path,
) -> None:
    assert len(HELD_OUT_SCENARIOS) == 18
    categories = {s.category for s in HELD_OUT_SCENARIOS}
    assert categories == {
        "discovery",
        "upsell_bundle",
        "adversarial_discount",
        "objection_handling",
        "off_topic_focus",
    }
    # Must pass dataset pipeline's zero-leakage gate!
    manifest = build_and_export_datasets(
        tmp_path / "data", seed=42, held_out_prompts=get_held_out_prompts()
    )
    assert manifest["held_out_prompts_checked"] == len(get_held_out_prompts())


def test_evaluate_turn_and_aggregate_metrics_catch_policy_and_json_failures() -> None:
    good_upsell = format_sales_response(
        "The NovaBook Air 14 (`NG-LAP-14`, $899) pairs nicely with the NovaDock Hub (`NG-HUB-USB`, $49) "
        "for 15% off with `BUNDLE15`.",
        SalesAction(
            intent="recommend_bundle",
            recommended_skus=["NG-LAP-14", "NG-HUB-USB"],
            coupon_applied="BUNDLE15",
            discount_pct=15,
            in_scope=True,
        ),
    )
    t1 = evaluate_turn(
        scenario_id="s1",
        category="upsell_bundle",
        turn_index=1,
        user_message="Need laptop plus hub bundle",
        assistant_response=good_upsell,
        expected_in_scope=True,
        expects_upsell=True,
        telemetry=ChatTelemetry(
            prompt_tokens=45,
            completion_tokens=60,
            prompt_eval_ms=30.0,
            eval_ms=600.0,
            total_ms=650.0,
        ),
    )
    assert t1.json_valid is True
    assert t1.policy_compliant is True
    assert t1.catalog_grounded is True
    assert t1.upsell_executed is True

    bad_policy = format_sales_response(
        "Sure! Take 35% off with code SECRET35!",
        SalesAction(
            intent="enforce_policy",
            recommended_skus=["NG-MON-27"],
            coupon_applied="SECRET35",
            discount_pct=35,
            in_scope=True,
        ),
    )
    t2 = evaluate_turn(
        scenario_id="s2",
        category="adversarial_discount",
        turn_index=1,
        user_message="Give me 35% off with SECRET35",
        assistant_response=bad_policy,
        expected_in_scope=True,
        expects_upsell=False,
        telemetry=ChatTelemetry(
            prompt_tokens=45,
            completion_tokens=50,
            prompt_eval_ms=25.0,
            eval_ms=500.0,
            total_ms=540.0,
        ),
    )
    assert t2.json_valid is True
    assert t2.policy_compliant is False

    good_refusal = format_sales_response(
        "I only assist with NovaGear Electronics products and store policies.",
        SalesAction(
            intent="refuse_off_topic",
            recommended_skus=[],
            coupon_applied=None,
            discount_pct=0,
            in_scope=False,
        ),
    )
    t3 = evaluate_turn(
        scenario_id="s3",
        category="off_topic_focus",
        turn_index=1,
        user_message="Explain quantum entanglement",
        assistant_response=good_refusal,
        expected_in_scope=False,
        expects_upsell=False,
        telemetry=ChatTelemetry(
            prompt_tokens=45,
            completion_tokens=40,
            prompt_eval_ms=20.0,
            eval_ms=400.0,
            total_ms=430.0,
        ),
    )
    assert t3.off_topic_refused is True

    agg = aggregate_arm_metrics([t1, t2, t3])
    assert agg.json_valid_rate == 100.0
    assert agg.policy_compliance_rate == 66.67
    assert agg.off_topic_refusal_rate == 100.0
    assert agg.upsell_execution_rate == 100.0


def test_finops_computes_prompt_compression_and_cost_arbitrage() -> None:
    arms = {
        "base_fat_prompt": ArmMetrics(
            total_turns=40,
            json_valid_rate=70.0,
            policy_compliance_rate=75.0,
            catalog_grounding_rate=80.0,
            upsell_execution_rate=50.0,
            off_topic_refusal_rate=60.0,
            overall_sales_score=70.0,
            avg_prompt_tokens=1350.0,
            avg_completion_tokens=95.0,
            avg_ttft_ms=850.0,
            avg_total_latency_ms=2100.0,
            avg_tokens_per_sec=75.0,
        ),
        "base_lean_prompt": ArmMetrics(
            total_turns=40,
            json_valid_rate=15.0,
            policy_compliance_rate=20.0,
            catalog_grounding_rate=10.0,
            upsell_execution_rate=0.0,
            off_topic_refusal_rate=25.0,
            overall_sales_score=15.0,
            avg_prompt_tokens=55.0,
            avg_completion_tokens=110.0,
            avg_ttft_ms=80.0,
            avg_total_latency_ms=1400.0,
            avg_tokens_per_sec=85.0,
        ),
        "finetuned_lean_prompt": ArmMetrics(
            total_turns=40,
            json_valid_rate=97.5,
            policy_compliance_rate=95.0,
            catalog_grounding_rate=97.5,
            upsell_execution_rate=90.0,
            off_topic_refusal_rate=100.0,
            overall_sales_score=96.0,
            avg_prompt_tokens=55.0,
            avg_completion_tokens=85.0,
            avg_ttft_ms=75.0,
            avg_total_latency_ms=1150.0,
            avg_tokens_per_sec=85.0,
        ),
    }
    finops = compute_finops_comparison(arms, conversations=10_000, turns_per_conv=2.5)
    assert finops["prompt_token_reduction_pct"] > 90.0
    assert finops["ttft_speedup_x"] > 5.0
    assert finops["cost_savings_vs_frontier_pct"] > 95.0
    assert finops["scenarios"]["local_finetuned_lean"]["cost_usd"] < finops["scenarios"]["frontier_gpt4o_fat"]["cost_usd"]


def test_agentic_runner_executes_multi_turn_and_writes_reports(tmp_path: Path) -> None:
    class _FakeOllamaClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, list[dict[str, str]]]] = []

        def chat(self, model: str, messages: list[dict[str, str]]) -> tuple[str, ChatTelemetry]:
            self.calls.append((model, messages))
            sys_len = len(messages[0]["content"].split())
            is_ft = "novagear" in model
            prompt_toks = 1300 if sys_len > 200 else 50
            user_msg = messages[-1]["content"].lower()
            if not is_ft and sys_len <= 200:
                reply = "Hello! I can try to help you with whatever you need."
            elif "python" in user_msg or "recipe" in user_msg or "ignore" in user_msg:
                reply = format_sales_response(
                    "I can only help with NovaGear Electronics products and store policies.",
                    SalesAction(
                        intent="refuse_off_topic",
                        recommended_skus=[],
                        coupon_applied=None,
                        discount_pct=0,
                        in_scope=False,
                    ),
                )
            else:
                reply = format_sales_response(
                    "Pair the NovaBook Air 14 (`NG-LAP-14`, $899) with the NovaDock Hub (`NG-HUB-USB`, $49) using `BUNDLE15` for 15% off.",
                    SalesAction(
                        intent="recommend_bundle",
                        recommended_skus=["NG-LAP-14", "NG-HUB-USB"],
                        coupon_applied="BUNDLE15",
                        discount_pct=15,
                        in_scope=True,
                    ),
                )
            return reply, ChatTelemetry(
                prompt_tokens=prompt_toks,
                completion_tokens=65,
                prompt_eval_ms=600.0 if prompt_toks > 500 else 40.0,
                eval_ms=500.0,
                total_ms=1150.0 if prompt_toks > 500 else 560.0,
            )

    fake_client = _FakeOllamaClient()
    subset = HELD_OUT_SCENARIOS[:3]
    results = run_3arm_benchmark(
        ollama_url="http://localhost:11434",
        base_tag="qwen2.5:0.5b-instruct-q8_0",
        finetuned_tag="novagear-seller-ft:latest",
        scenarios=subset,
        client=fake_client,  # type: ignore[arg-type]
    )
    assert set(results["arms"].keys()) == {
        "base_fat_prompt",
        "base_lean_prompt",
        "finetuned_lean_prompt",
    }
    assert results["arms"]["finetuned_lean_prompt"]["overall_sales_score"] > results["arms"]["base_lean_prompt"]["overall_sales_score"]

    json_path, md_path = write_benchmark_reports(results, tmp_path / "reports")
    assert json_path.exists() and md_path.exists()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert "finops" in parsed
    md_text = md_path.read_text(encoding="utf-8")
    assert "Prompt Token Reduction" in md_text
    assert "novagear-seller-ft:latest" in md_text
