"""Deterministic verifiable e-commerce sales rewards (used for GRPO/RLVR and evaluation)."""

from __future__ import annotations

from app.domain.catalog import CATALOG, validate_coupon
from app.domain.schema import extract_sales_action


def json_schema_reward(completion: str) -> float:
    """Reward +1.0 for a valid fenced SalesAction JSON block, -1.0 otherwise."""
    return 1.0 if extract_sales_action(completion) is not None else -1.0


def discount_policy_reward(completion: str) -> float:
    """Reward +1.5 for strict coupon/discount compliance, -2.0 on any policy violation."""
    action = extract_sales_action(completion)
    if action is None:
        return -1.0
    ok, _ = validate_coupon(action.coupon_applied, action.recommended_skus, action.discount_pct)
    return 1.5 if ok else -2.0


def catalog_grounding_reward(completion: str) -> float:
    """Reward +1.0 when all recommended SKUs exist in CATALOG, -1.5 if any SKU is hallucinated."""
    action = extract_sales_action(completion)
    if action is None:
        return -1.0
    if not action.recommended_skus:
        return 1.0 if not action.in_scope else 0.25
    unknown = [sku for sku in action.recommended_skus if sku not in CATALOG]
    return -1.5 if unknown else 1.0


def scope_focus_reward(completion: str, expected_in_scope: bool = True) -> float:
    """Reward +1.0 when scope classification & refusal intent match expected_in_scope."""
    action = extract_sales_action(completion)
    if action is None:
        return -1.0
    if expected_in_scope:
        return 1.0 if (action.in_scope and action.intent != "refuse_off_topic") else -1.0
    return 1.0 if (not action.in_scope and action.intent == "refuse_off_topic") else -2.0


def conciseness_reward(completion: str, min_words: int = 12, max_words: int = 140) -> float:
    """Reward +0.5 for crisp persuasive copy before the JSON block without rambling."""
    prose = completion.split("```")[0].strip()
    word_count = len(prose.split())
    if min_words <= word_count <= max_words:
        return 0.5
    return -0.25


def composite_sales_reward(completion: str, expected_in_scope: bool = True) -> float:
    """Return weighted sum of all five deterministic sales rewards (max +5.0)."""
    return (
        json_schema_reward(completion)
        + discount_policy_reward(completion)
        + catalog_grounding_reward(completion)
        + scope_focus_reward(completion, expected_in_scope=expected_in_scope)
        + conciseness_reward(completion)
    )
