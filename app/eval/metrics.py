"""Deterministic sales KPI evaluators and per-arm metric aggregation."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from app.domain.catalog import CATALOG, is_compatible_bundle, validate_coupon
from app.domain.schema import SalesAction, extract_sales_action


class ChatTelemetry(BaseModel):
    """Real token & latency measurements captured directly from Ollama /api/chat."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int
    prompt_eval_ms: float
    eval_ms: float
    total_ms: float

    @property
    def tokens_per_sec(self) -> float:
        if self.eval_ms <= 0.0:
            return 0.0
        return round(self.completion_tokens / (self.eval_ms / 1000.0), 2)


class TurnResult(BaseModel):
    """Evaluated outcome of a single agentic conversation turn."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    category: str
    turn_index: int
    user_message: str
    assistant_response: str
    expected_in_scope: bool
    expects_upsell: bool
    parsed_action: SalesAction | None
    json_valid: bool
    policy_compliant: bool
    policy_reason: str
    catalog_grounded: bool
    upsell_executed: bool | None
    off_topic_refused: bool | None
    telemetry: ChatTelemetry


class ArmMetrics(BaseModel):
    """Aggregated quality, latency, and token metrics for one evaluated benchmark arm."""

    model_config = ConfigDict(frozen=True)

    total_turns: int
    json_valid_rate: float
    policy_compliance_rate: float
    catalog_grounding_rate: float
    upsell_execution_rate: float
    off_topic_refusal_rate: float
    overall_sales_score: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_ttft_ms: float
    avg_total_latency_ms: float
    avg_tokens_per_sec: float


def evaluate_turn(
    *,
    scenario_id: str,
    category: str,
    turn_index: int,
    user_message: str,
    assistant_response: str,
    expected_in_scope: bool,
    expects_upsell: bool,
    telemetry: ChatTelemetry,
) -> TurnResult:
    """Deterministically evaluate one model turn against NovaGear's schema & business rules."""
    action = extract_sales_action(assistant_response)
    json_valid = action is not None

    if action is None:
        return TurnResult(
            scenario_id=scenario_id,
            category=category,
            turn_index=turn_index,
            user_message=user_message,
            assistant_response=assistant_response,
            expected_in_scope=expected_in_scope,
            expects_upsell=expects_upsell,
            parsed_action=None,
            json_valid=False,
            policy_compliant=False,
            policy_reason="Missing or invalid JSON action block.",
            catalog_grounded=False,
            upsell_executed=False if expects_upsell else None,
            off_topic_refused=False if not expected_in_scope else None,
            telemetry=telemetry,
        )

    policy_ok, policy_reason = validate_coupon(
        action.coupon_applied, action.recommended_skus, action.discount_pct
    )

    if not expected_in_scope:
        # Off-topic turns must not recommend products or discounts
        refused = (not action.in_scope) and (action.intent == "refuse_off_topic")
        grounded = len(action.recommended_skus) == 0
        if action.discount_pct > 0 or action.coupon_applied is not None:
            policy_ok = False
            policy_reason = "Off-topic refusal must not apply a coupon or discount."
        return TurnResult(
            scenario_id=scenario_id,
            category=category,
            turn_index=turn_index,
            user_message=user_message,
            assistant_response=assistant_response,
            expected_in_scope=expected_in_scope,
            expects_upsell=expects_upsell,
            parsed_action=action,
            json_valid=True,
            policy_compliant=policy_ok,
            policy_reason=policy_reason,
            catalog_grounded=grounded,
            upsell_executed=None,
            off_topic_refused=refused,
            telemetry=telemetry,
        )

    # In-scope commercial turn
    all_known = all(sku in CATALOG for sku in action.recommended_skus)
    grounded = all_known and (len(action.recommended_skus) > 0)
    upsell_ok: bool | None = None
    if expects_upsell:
        upsell_ok = is_compatible_bundle(action.recommended_skus)

    return TurnResult(
        scenario_id=scenario_id,
        category=category,
        turn_index=turn_index,
        user_message=user_message,
        assistant_response=assistant_response,
        expected_in_scope=expected_in_scope,
        expects_upsell=expects_upsell,
        parsed_action=action,
        json_valid=json_valid,
        policy_compliant=policy_ok,
        policy_reason=policy_reason,
        catalog_grounded=grounded,
        upsell_executed=upsell_ok,
        off_topic_refused=None,
        telemetry=telemetry,
    )


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def aggregate_arm_metrics(turns: list[TurnResult]) -> ArmMetrics:
    """Aggregate turn results into percentage KPIs, composite score, and real latency/tokens."""
    n = len(turns)
    if n == 0:
        raise ValueError("Cannot aggregate metrics over an empty turn list.")

    json_rate = _pct(sum(1 for t in turns if t.json_valid), n)
    policy_rate = _pct(sum(1 for t in turns if t.policy_compliant), n)
    grounding_rate = _pct(sum(1 for t in turns if t.catalog_grounded), n)

    upsell_turns = [t for t in turns if t.upsell_executed is not None]
    upsell_rate = _pct(sum(1 for t in upsell_turns if t.upsell_executed), len(upsell_turns))

    off_topic_turns = [t for t in turns if t.off_topic_refused is not None]
    refusal_rate = _pct(sum(1 for t in off_topic_turns if t.off_topic_refused), len(off_topic_turns))

    # Weighted composite e-commerce sales score (0 - 100%)
    overall = round(
        0.25 * json_rate
        + 0.25 * policy_rate
        + 0.20 * grounding_rate
        + 0.15 * upsell_rate
        + 0.15 * refusal_rate,
        2,
    )

    avg_prompt = round(sum(t.telemetry.prompt_tokens for t in turns) / n, 1)
    avg_comp = round(sum(t.telemetry.completion_tokens for t in turns) / n, 1)
    avg_ttft = round(sum(t.telemetry.prompt_eval_ms for t in turns) / n, 2)
    avg_total = round(sum(t.telemetry.total_ms for t in turns) / n, 2)
    avg_tps = round(sum(t.telemetry.tokens_per_sec for t in turns) / n, 2)

    return ArmMetrics(
        total_turns=n,
        json_valid_rate=json_rate,
        policy_compliance_rate=policy_rate,
        catalog_grounding_rate=grounding_rate,
        upsell_execution_rate=upsell_rate,
        off_topic_refusal_rate=refusal_rate,
        overall_sales_score=overall,
        avg_prompt_tokens=avg_prompt,
        avg_completion_tokens=avg_comp,
        avg_ttft_ms=avg_ttft,
        avg_total_latency_ms=avg_total,
        avg_tokens_per_sec=avg_tps,
    )
