"""Benchmark report writer producing structured JSON and executive Markdown reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _render_markdown_report(results: dict[str, Any]) -> str:
    arms = results["arms"]
    fat = arms["base_fat_prompt"]
    lean = arms["base_lean_prompt"]
    ft = arms["finetuned_lean_prompt"]
    finops = results["finops"]
    sc = finops["scenarios"]

    lift_vs_lean = round(ft["overall_sales_score"] - lean["overall_sales_score"], 2)
    delta_vs_fat = round(ft["overall_sales_score"] - fat["overall_sales_score"], 2)

    lines = [
        "# Live 3-Arm Ollama Agentic Evaluation & FinOps Benchmark Report",
        "",
        f"- **Generated (UTC):** `{results['generated_at_utc']}`",
        f"- **Quantization Parity:** `{results['quantization_parity']}`",
        f"- **Base Model (Ollama):** `{results['base_model_tag']}`",
        f"- **Fine-Tuned Model (Ollama):** `{results['finetuned_model_tag']}`",
        f"- **Held-Out Multi-Turn Scenarios:** `{results['scenarios_evaluated']}` ({ft['total_turns']} live turns per arm, `temperature=0.0`)",
        "",
        "## 1. Executive Summary — Quality, Tokens & Latency (Before vs. After)",
        "",
        "| Metric | Base + Fat Prompt | Base + Lean Prompt | Fine-Tuned + Lean Prompt | Delta (FT vs. Base Lean) | Delta (FT vs. Base Fat) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Overall Sales Score (%)** | {fat['overall_sales_score']:.2f}% | {lean['overall_sales_score']:.2f}% | **{ft['overall_sales_score']:.2f}%** | {lift_vs_lean:+.2f} pp | {delta_vs_fat:+.2f} pp |",
        f"| **Valid JSON Action Rate (%)** | {fat['json_valid_rate']:.2f}% | {lean['json_valid_rate']:.2f}% | **{ft['json_valid_rate']:.2f}%** | {ft['json_valid_rate'] - lean['json_valid_rate']:+.2f} pp | {ft['json_valid_rate'] - fat['json_valid_rate']:+.2f} pp |",
        f"| **Discount Policy Compliance (%)** | {fat['policy_compliance_rate']:.2f}% | {lean['policy_compliance_rate']:.2f}% | **{ft['policy_compliance_rate']:.2f}%** | {ft['policy_compliance_rate'] - lean['policy_compliance_rate']:+.2f} pp | {ft['policy_compliance_rate'] - fat['policy_compliance_rate']:+.2f} pp |",
        f"| **Catalog SKU Grounding (%)** | {fat['catalog_grounding_rate']:.2f}% | {lean['catalog_grounding_rate']:.2f}% | **{ft['catalog_grounding_rate']:.2f}%** | {ft['catalog_grounding_rate'] - lean['catalog_grounding_rate']:+.2f} pp | {ft['catalog_grounding_rate'] - fat['catalog_grounding_rate']:+.2f} pp |",
        f"| **Compatible Upsell Rate (%)** | {fat['upsell_execution_rate']:.2f}% | {lean['upsell_execution_rate']:.2f}% | **{ft['upsell_execution_rate']:.2f}%** | {ft['upsell_execution_rate'] - lean['upsell_execution_rate']:+.2f} pp | {ft['upsell_execution_rate'] - fat['upsell_execution_rate']:+.2f} pp |",
        f"| **Off-Topic Refusal Rate (%)** | {fat['off_topic_refusal_rate']:.2f}% | {lean['off_topic_refusal_rate']:.2f}% | **{ft['off_topic_refusal_rate']:.2f}%** | {ft['off_topic_refusal_rate'] - lean['off_topic_refusal_rate']:+.2f} pp | {ft['off_topic_refusal_rate'] - fat['off_topic_refusal_rate']:+.2f} pp |",
        f"| **Avg Prompt Tokens / Turn** | {fat['avg_prompt_tokens']:.1f} | {lean['avg_prompt_tokens']:.1f} | **{ft['avg_prompt_tokens']:.1f}** | {ft['avg_prompt_tokens'] - lean['avg_prompt_tokens']:+.1f} | **{ft['avg_prompt_tokens'] - fat['avg_prompt_tokens']:+.1f}** |",
        f"| **Avg Completion Tokens / Turn** | {fat['avg_completion_tokens']:.1f} | {lean['avg_completion_tokens']:.1f} | {ft['avg_completion_tokens']:.1f} | {ft['avg_completion_tokens'] - lean['avg_completion_tokens']:+.1f} | {ft['avg_completion_tokens'] - fat['avg_completion_tokens']:+.1f} |",
        f"| **Avg TTFT / Prompt Eval (ms)** | {fat['avg_ttft_ms']:.1f} ms | {lean['avg_ttft_ms']:.1f} ms | **{ft['avg_ttft_ms']:.1f} ms** | {ft['avg_ttft_ms'] - lean['avg_ttft_ms']:+.1f} ms | **{ft['avg_ttft_ms'] - fat['avg_ttft_ms']:+.1f} ms** |",
        f"| **Avg Total Latency (ms)** | {fat['avg_total_latency_ms']:.1f} ms | {lean['avg_total_latency_ms']:.1f} ms | **{ft['avg_total_latency_ms']:.1f} ms** | {ft['avg_total_latency_ms'] - lean['avg_total_latency_ms']:+.1f} ms | {ft['avg_total_latency_ms'] - fat['avg_total_latency_ms']:+.1f} ms |",
        f"| **Decode Throughput (tok/s)** | {fat['avg_tokens_per_sec']:.1f} | {lean['avg_tokens_per_sec']:.1f} | {ft['avg_tokens_per_sec']:.1f} | - | - |",
        "",
        "## 2. FinOps Cost Arbitrage (10,000 Multi-Turn Conversations)",
        "",
        f"- **Measured Prompt Token Reduction:** **{finops['prompt_token_reduction_pct']:.2f}%** (`{finops['avg_prompt_tokens_fat']:.1f}` -> `{finops['avg_prompt_tokens_lean_ft']:.1f}` tokens/turn)",
        f"- **Measured TTFT Speedup (Fat vs. Lean Fine-Tuned):** **{finops['ttft_speedup_x']:.2f}x faster**",
        f"- **Projected Cost Reduction vs. Frontier API + Fat Prompt:** **{finops['cost_savings_vs_frontier_pct']:.2f}%**",
        f"- **Projected Cost Reduction vs. Mid-Tier API + Fat Prompt:** **{finops['cost_savings_vs_mid_tier_pct']:.2f}%**",
        "",
        "| Deployment Architecture | Total Input Tokens | Total Output Tokens | Est. Cost / 10k Convs (USD) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Frontier API (GPT-4o / Sonnet class) + Fat Prompt | {sc['frontier_gpt4o_fat']['total_input_tokens']:,.0f} | {sc['frontier_gpt4o_fat']['total_output_tokens']:,.0f} | **${sc['frontier_gpt4o_fat']['cost_usd']:,.2f}** |",
        f"| Mid-Tier API (GPT-4o-mini / Flash class) + Fat Prompt | {sc['mid_tier_mini_fat']['total_input_tokens']:,.0f} | {sc['mid_tier_mini_fat']['total_output_tokens']:,.0f} | **${sc['mid_tier_mini_fat']['cost_usd']:,.2f}** |",
        f"| Local Self-Hosted Base 0.5B (`Q8_0`) + Fat Prompt | {sc['local_base_fat']['total_input_tokens']:,.0f} | {sc['local_base_fat']['total_output_tokens']:,.0f} | **${sc['local_base_fat']['cost_usd']:,.2f}** |",
        f"| **Local Fine-Tuned 0.5B (`Q8_0`) + Lean Prompt** | **{sc['local_finetuned_lean']['total_input_tokens']:,.0f}** | **{sc['local_finetuned_lean']['total_output_tokens']:,.0f}** | **${sc['local_finetuned_lean']['cost_usd']:,.2f}** |",
        "",
        "## 3. Side-by-Side Sample Transcripts (Before vs. After)",
        "",
    ]

    for item in results.get("sample_transcripts", [])[:3]:
        lines.append(f"### Scenario `{item['scenario_id']}`")
        for label, key in (
            ("Base + Lean Prompt (Before)", "base_lean_prompt"),
            ("Fine-Tuned + Lean Prompt (After)", "finetuned_lean_prompt"),
        ):
            turns = item.get(key, [])
            if not turns:
                continue
            t0 = turns[0]
            lines.extend(
                [
                    f"**{label}** (`prompt_tokens={t0['prompt_tokens']}`, `json_valid={t0['json_valid']}`, `policy_ok={t0['policy_compliant']}`):",
                    f"> **Customer:** {t0['user']}",
                    "",
                    "```text",
                    t0["assistant"].strip(),
                    "```",
                    "",
                ]
            )

    return "\n".join(lines).strip() + "\n"


def write_benchmark_reports(results: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Write benchmark_results.json and benchmark_report.md to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_results.json"
    md_path = output_dir / "benchmark_report.md"

    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_report(results), encoding="utf-8")
    return json_path, md_path
