"""FastAPI service exposing health, live seller chat, benchmark results, and FinOps simulator."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.domain.prompts import FAT_SYSTEM_PROMPT, LEAN_SYSTEM_PROMPT
from app.domain.schema import extract_sales_action
from app.eval.agentic_runner import OllamaChatClient
from app.eval.finops import compute_finops_comparison
from app.eval.metrics import ArmMetrics
from app.export.ollama_deployer import OllamaDeployer

app = FastAPI(
    title="NovaGear AI Sales Fine-Tuning & FinOps API",
    version="1.0.0",
    description=(
        "Live Ollama inference proxy, agentic benchmark inspector, and FinOps cost-arbitrage "
        "simulator for the Qwen2.5-0.5B e-commerce sales specialist."
    ),
)


class ChatRequest(BaseModel):
    """Single-turn or multi-turn chat payload."""

    message: str = Field(min_length=1)
    history: list[dict[str, str]] = Field(default_factory=list)
    use_finetuned: bool = True
    use_fat_prompt: bool = False


class FinOpsSimulateRequest(BaseModel):
    """Custom production volume inputs for FinOps cost-arbitrage simulation."""

    conversations: int = Field(default=10_000, ge=1)
    turns_per_conv: float = Field(default=2.5, gt=0.0)
    fat_prompt_tokens: float = Field(default=1350.0, gt=0.0)
    lean_prompt_tokens: float = Field(default=55.0, gt=0.0)
    avg_completion_tokens: float = Field(default=85.0, gt=0.0)


@app.get("/health")
def health() -> dict[str, Any]:
    """Report API, Ollama reachability, and fine-tuned model readiness without crashing."""
    deployer = OllamaDeployer(base_url=settings.ollama_base_url)
    reachable = deployer.is_healthy()
    models = deployer.list_models() if reachable else []
    ft_ready = settings.ollama_finetuned_model in models
    base_ready = settings.ollama_base_model in models
    return {
        "status": "ok" if (reachable and ft_ready) else "degraded",
        "ollama_reachable": reachable,
        "base_model_ready": base_ready,
        "finetuned_model_ready": ft_ready,
        "registered_models": models,
    }


@app.post("/api/v1/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    """Query either the fine-tuned or base Q8_0 model in Ollama and return parsed SalesAction."""
    model_tag = (
        settings.ollama_finetuned_model if req.use_finetuned else settings.ollama_base_model
    )
    sys_prompt = FAT_SYSTEM_PROMPT if req.use_fat_prompt else LEAN_SYSTEM_PROMPT
    messages = (
        [{"role": "system", "content": sys_prompt}]
        + list(req.history)
        + [{"role": "user", "content": req.message}]
    )
    client = OllamaChatClient(base_url=settings.ollama_base_url)
    try:
        reply, telemetry = client.chat(model_tag, messages)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    parsed = extract_sales_action(reply)
    return {
        "model": model_tag,
        "prompt_mode": "fat" if req.use_fat_prompt else "lean",
        "response": reply,
        "parsed_action": parsed.model_dump() if parsed else None,
        "telemetry": telemetry.model_dump(),
    }


@app.get("/api/v1/benchmark/latest")
def latest_benchmark() -> dict[str, Any]:
    """Return the most recent persisted 3-arm Ollama agentic benchmark report."""
    report_path = settings.resolve_path(settings.reports_dir) / "benchmark_results.json"
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No benchmark report found yet. Run `python -m app.cli eval` first.",
        )
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.post("/api/v1/finops/simulate")
def simulate_finops(req: FinOpsSimulateRequest) -> dict[str, Any]:
    """Simulate FinOps cost reduction across custom enterprise conversation volumes."""
    dummy_fat = ArmMetrics(
        total_turns=1,
        json_valid_rate=0.0,
        policy_compliance_rate=0.0,
        catalog_grounding_rate=0.0,
        upsell_execution_rate=0.0,
        off_topic_refusal_rate=0.0,
        overall_sales_score=0.0,
        avg_prompt_tokens=req.fat_prompt_tokens,
        avg_completion_tokens=req.avg_completion_tokens,
        avg_ttft_ms=800.0,
        avg_total_latency_ms=1800.0,
        avg_tokens_per_sec=70.0,
    )
    dummy_ft = dummy_fat.model_copy(
        update={
            "avg_prompt_tokens": req.lean_prompt_tokens,
            "avg_ttft_ms": 60.0,
            "avg_total_latency_ms": 950.0,
        }
    )
    return compute_finops_comparison(
        {"base_fat_prompt": dummy_fat, "finetuned_lean_prompt": dummy_ft},
        conversations=req.conversations,
        turns_per_conv=req.turns_per_conv,
    )
