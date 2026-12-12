"""FinOps token compression and production cost-arbitrage modeling engine."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from app.eval.metrics import ArmMetrics


class PricingTier(BaseModel):
    """Published token pricing (USD per 1M tokens) or amortized self-hosted compute equivalent."""

    model_config = ConfigDict(frozen=True)

    name: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    notes: str


DEFAULT_PRICING_TIERS: dict[str, PricingTier] = {
    "frontier_gpt4o": PricingTier(
        name="Frontier Tier (GPT-4o / Claude Sonnet class)",
        input_usd_per_1m=2.50,
        output_usd_per_1m=10.00,
        notes="Public frontier API pricing with uncached multi-turn Fat System Prompt.",
    ),
    "mid_tier_mini": PricingTier(
        name="Mid Tier (GPT-4o-mini / Gemini Flash class)",
        input_usd_per_1m=0.15,
        output_usd_per_1m=0.60,
        notes="Low-cost cloud API with Fat System Prompt.",
    ),
    "local_self_hosted_0_5b": PricingTier(
        name="Self-Hosted Local 0.5B Q8_0 (Ollama / llama.cpp)",
        input_usd_per_1m=0.015,
        output_usd_per_1m=0.030,
        notes="Amortized self-hosted CPU/edge compute & electricity (~$0.015/1M in, $0.03/1M out).",
    ),
}


def _project_cost_usd(
    *,
    avg_prompt_tokens: float,
    avg_completion_tokens: float,
    conversations: int,
    turns_per_conv: float,
    tier: PricingTier,
) -> dict[str, float]:
    total_turns = conversations * turns_per_conv
    total_in_tokens = total_turns * avg_prompt_tokens
    total_out_tokens = total_turns * avg_completion_tokens
    in_cost = (total_in_tokens / 1_000_000.0) * tier.input_usd_per_1m
    out_cost = (total_out_tokens / 1_000_000.0) * tier.output_usd_per_1m
    total_cost = in_cost + out_cost
    return {
        "total_input_tokens": round(total_in_tokens, 0),
        "total_output_tokens": round(total_out_tokens, 0),
        "input_cost_usd": round(in_cost, 4),
        "output_cost_usd": round(out_cost, 4),
        "cost_usd": round(total_cost, 4),
    }


def compute_finops_comparison(
    arms: dict[str, ArmMetrics],
    *,
    conversations: int = 10_000,
    turns_per_conv: float = 2.5,
) -> dict[str, Any]:
    """Compute real prompt token compression %, TTFT speedup, and $/10k conversation savings."""
    fat = arms["base_fat_prompt"]
    ft = arms["finetuned_lean_prompt"]

    prompt_reduction_pct = (
        round(100.0 * (fat.avg_prompt_tokens - ft.avg_prompt_tokens) / fat.avg_prompt_tokens, 2)
        if fat.avg_prompt_tokens > 0
        else 0.0
    )
    ttft_speedup_x = (
        round(fat.avg_ttft_ms / ft.avg_ttft_ms, 2) if ft.avg_ttft_ms > 0 else 1.0
    )

    frontier_fat = _project_cost_usd(
        avg_prompt_tokens=fat.avg_prompt_tokens,
        avg_completion_tokens=fat.avg_completion_tokens,
        conversations=conversations,
        turns_per_conv=turns_per_conv,
        tier=DEFAULT_PRICING_TIERS["frontier_gpt4o"],
    )
    mid_fat = _project_cost_usd(
        avg_prompt_tokens=fat.avg_prompt_tokens,
        avg_completion_tokens=fat.avg_completion_tokens,
        conversations=conversations,
        turns_per_conv=turns_per_conv,
        tier=DEFAULT_PRICING_TIERS["mid_tier_mini"],
    )
    local_fat = _project_cost_usd(
        avg_prompt_tokens=fat.avg_prompt_tokens,
        avg_completion_tokens=fat.avg_completion_tokens,
        conversations=conversations,
        turns_per_conv=turns_per_conv,
        tier=DEFAULT_PRICING_TIERS["local_self_hosted_0_5b"],
    )
    local_ft_lean = _project_cost_usd(
        avg_prompt_tokens=ft.avg_prompt_tokens,
        avg_completion_tokens=ft.avg_completion_tokens,
        conversations=conversations,
        turns_per_conv=turns_per_conv,
        tier=DEFAULT_PRICING_TIERS["local_self_hosted_0_5b"],
    )
    # Same-API prompt compression savings (e.g., if running fine-tuned model at Mid-Tier rates)
    mid_lean = _project_cost_usd(
        avg_prompt_tokens=ft.avg_prompt_tokens,
        avg_completion_tokens=ft.avg_completion_tokens,
        conversations=conversations,
        turns_per_conv=turns_per_conv,
        tier=DEFAULT_PRICING_TIERS["mid_tier_mini"],
    )

    savings_vs_frontier = (
        round(
            100.0 * (frontier_fat["cost_usd"] - local_ft_lean["cost_usd"]) / frontier_fat["cost_usd"],
            2,
        )
        if frontier_fat["cost_usd"] > 0
        else 0.0
    )
    savings_vs_mid = (
        round(
            100.0 * (mid_fat["cost_usd"] - local_ft_lean["cost_usd"]) / mid_fat["cost_usd"],
            2,
        )
        if mid_fat["cost_usd"] > 0
        else 0.0
    )
    savings_same_local = (
        round(
            100.0 * (local_fat["cost_usd"] - local_ft_lean["cost_usd"]) / local_fat["cost_usd"],
            2,
        )
        if local_fat["cost_usd"] > 0
        else 0.0
    )

    return {
        "conversations_modeled": conversations,
        "turns_per_conversation": turns_per_conv,
        "avg_prompt_tokens_fat": fat.avg_prompt_tokens,
        "avg_prompt_tokens_lean_ft": ft.avg_prompt_tokens,
        "prompt_token_reduction_pct": prompt_reduction_pct,
        "ttft_speedup_x": ttft_speedup_x,
        "cost_savings_vs_frontier_pct": savings_vs_frontier,
        "cost_savings_vs_mid_tier_pct": savings_vs_mid,
        "cost_savings_same_local_prompt_compression_pct": savings_same_local,
        "scenarios": {
            "frontier_gpt4o_fat": frontier_fat,
            "mid_tier_mini_fat": mid_fat,
            "mid_tier_mini_lean": mid_lean,
            "local_base_fat": local_fat,
            "local_finetuned_lean": local_ft_lean,
        },
    }
