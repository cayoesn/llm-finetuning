"""Live 3-arm multi-turn agentic evaluation harness against Dockerized Ollama."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

from app.domain.prompts import FAT_SYSTEM_PROMPT, LEAN_SYSTEM_PROMPT
from app.eval.finops import compute_finops_comparison
from app.eval.metrics import (
    ArmMetrics,
    ChatTelemetry,
    TurnResult,
    aggregate_arm_metrics,
    evaluate_turn,
)
from app.eval.scenarios import HELD_OUT_SCENARIOS, CustomerScenario


class ChatClientProtocol(Protocol):
    """Minimal chat interface allowing live Ollama HTTP calls or hermetic test doubles."""

    def chat(self, model: str, messages: list[dict[str, str]]) -> tuple[str, ChatTelemetry]: ...


class OllamaChatClient:
    """Synchronous deterministic Ollama /api/chat client capturing native token & latency metrics."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout_sec: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def chat(self, model: str, messages: list[dict[str, str]]) -> tuple[str, ChatTelemetry]:
        """Send multi-turn chat history to Ollama at temperature=0.0 and return reply + telemetry."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 220,
                "num_ctx": 4096,
            },
        }
        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Ollama chat failed for model '{model}' at {self.base_url}: {exc}"
            ) from exc

        data = resp.json()
        content = str(data.get("message", {}).get("content", ""))
        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))
        prompt_eval_ms = round(float(data.get("prompt_eval_duration", 0)) / 1_000_000.0, 2)
        eval_ms = round(float(data.get("eval_duration", 0)) / 1_000_000.0, 2)
        total_ms = round(float(data.get("total_duration", 0)) / 1_000_000.0, 2)

        telemetry = ChatTelemetry(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_eval_ms=prompt_eval_ms,
            eval_ms=eval_ms,
            total_ms=total_ms,
        )
        return content, telemetry


def _run_arm(
    *,
    arm_name: str,
    model_tag: str,
    system_prompt: str,
    scenarios: list[CustomerScenario],
    client: ChatClientProtocol,
) -> tuple[ArmMetrics, list[TurnResult]]:
    turn_results: list[TurnResult] = []
    for scenario in scenarios:
        history: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        prev_reply = ""
        for idx, turn_spec in enumerate(scenario.turns, start=1):
            if (
                idx > 1
                and turn_spec.if_bundle_mentioned_message
                and "bundle15" in prev_reply.lower()
            ):
                user_msg = turn_spec.if_bundle_mentioned_message
            else:
                user_msg = turn_spec.default_message

            history.append({"role": "user", "content": user_msg})
            reply, telemetry = client.chat(model_tag, history)
            history.append({"role": "assistant", "content": reply})
            prev_reply = reply

            turn_results.append(
                evaluate_turn(
                    scenario_id=scenario.id,
                    category=scenario.category,
                    turn_index=idx,
                    user_message=user_msg,
                    assistant_response=reply,
                    expected_in_scope=turn_spec.expected_in_scope,
                    expects_upsell=turn_spec.expects_upsell,
                    telemetry=telemetry,
                )
            )
    return aggregate_arm_metrics(turn_results), turn_results


def _per_category_summary(turns: list[TurnResult]) -> dict[str, dict[str, float]]:
    by_cat: dict[str, list[TurnResult]] = {}
    for t in turns:
        by_cat.setdefault(t.category, []).append(t)
    summary: dict[str, dict[str, float]] = {}
    for cat, items in sorted(by_cat.items()):
        m = aggregate_arm_metrics(items)
        summary[cat] = {
            "turns": float(m.total_turns),
            "json_valid_rate": m.json_valid_rate,
            "policy_compliance_rate": m.policy_compliance_rate,
            "catalog_grounding_rate": m.catalog_grounding_rate,
            "overall_sales_score": m.overall_sales_score,
        }
    return summary


def run_3arm_benchmark(
    *,
    ollama_url: str,
    base_tag: str,
    finetuned_tag: str,
    scenarios: list[CustomerScenario] | None = None,
    client: ChatClientProtocol | None = None,
) -> dict[str, Any]:
    """Execute live 3-arm Before vs. After comparison on held-out multi-turn scenarios."""
    eval_scenarios = scenarios or HELD_OUT_SCENARIOS
    chat_client: ChatClientProtocol = client or OllamaChatClient(base_url=ollama_url)

    arm_configs = [
        ("base_fat_prompt", base_tag, FAT_SYSTEM_PROMPT),
        ("base_lean_prompt", base_tag, LEAN_SYSTEM_PROMPT),
        ("finetuned_lean_prompt", finetuned_tag, LEAN_SYSTEM_PROMPT),
    ]

    arm_metrics: dict[str, ArmMetrics] = {}
    arm_turns: dict[str, list[TurnResult]] = {}
    arm_categories: dict[str, dict[str, dict[str, float]]] = {}

    for arm_name, model_tag, sys_prompt in arm_configs:
        metrics, turns = _run_arm(
            arm_name=arm_name,
            model_tag=model_tag,
            system_prompt=sys_prompt,
            scenarios=eval_scenarios,
            client=chat_client,
        )
        arm_metrics[arm_name] = metrics
        arm_turns[arm_name] = turns
        arm_categories[arm_name] = _per_category_summary(turns)

    finops = compute_finops_comparison(arm_metrics, conversations=10_000, turns_per_conv=2.5)

    # Extract representative side-by-side transcripts (first turn of 4 diverse scenarios)
    sample_ids = list(dict.fromkeys(s.id for s in eval_scenarios))[:5]
    transcripts: list[dict[str, Any]] = []
    for sid in sample_ids:
        entry: dict[str, Any] = {"scenario_id": sid}
        for arm_name in ("base_fat_prompt", "base_lean_prompt", "finetuned_lean_prompt"):
            matching = [t for t in arm_turns[arm_name] if t.scenario_id == sid]
            entry[arm_name] = [
                {
                    "turn": t.turn_index,
                    "user": t.user_message,
                    "assistant": t.assistant_response,
                    "json_valid": t.json_valid,
                    "policy_compliant": t.policy_compliant,
                    "prompt_tokens": t.telemetry.prompt_tokens,
                    "ttft_ms": t.telemetry.prompt_eval_ms,
                }
                for t in matching
            ]
        transcripts.append(entry)

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "quantization_parity": "Q8_0 vs Q8_0",
        "base_model_tag": base_tag,
        "finetuned_model_tag": finetuned_tag,
        "scenarios_evaluated": len(eval_scenarios),
        "arms": {k: v.model_dump() for k, v in arm_metrics.items()},
        "per_category": arm_categories,
        "finops": finops,
        "sample_transcripts": transcripts,
    }
