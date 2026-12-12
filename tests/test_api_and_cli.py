"""Tests for FastAPI inspection/demo API and CLI orchestrator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import app as fastapi_app
from app.cli import build_parser
from app.domain.schema import SalesAction, format_sales_response
from app.eval.metrics import ChatTelemetry


def test_health_degrades_gracefully_when_ollama_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api.main.OllamaDeployer.is_healthy", lambda self: False)
    monkeypatch.setattr("app.api.main.OllamaDeployer.list_models", lambda self: [])
    client = TestClient(fastapi_app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["ollama_reachable"] is False
    assert body["finetuned_model_ready"] is False


def test_chat_benchmark_and_finops_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply_text = format_sales_response(
        "The NovaBook Air 14 (`NG-LAP-14`, $899) ships free with `WELCOME10` (10% off).",
        SalesAction(
            intent="recommend",
            recommended_skus=["NG-LAP-14"],
            coupon_applied="WELCOME10",
            discount_pct=10,
            in_scope=True,
        ),
    )

    def _fake_chat(self, model: str, messages: list[dict[str, str]]) -> tuple[str, ChatTelemetry]:
        return reply_text, ChatTelemetry(
            prompt_tokens=48,
            completion_tokens=55,
            prompt_eval_ms=35.0,
            eval_ms=410.0,
            total_ms=455.0,
        )

    monkeypatch.setattr("app.api.main.OllamaChatClient.chat", _fake_chat)
    monkeypatch.setattr("app.api.main.settings.reports_dir", tmp_path)

    client = TestClient(fastapi_app)

    # Benchmark missing -> 404
    assert client.get("/api/v1/benchmark/latest").status_code == 404

    # Benchmark present -> 200
    (tmp_path / "benchmark_results.json").write_text(
        json.dumps({"quantization_parity": "Q8_0 vs Q8_0", "arms": {}}),
        encoding="utf-8",
    )
    bench_resp = client.get("/api/v1/benchmark/latest")
    assert bench_resp.status_code == 200
    assert bench_resp.json()["quantization_parity"] == "Q8_0 vs Q8_0"

    # Chat endpoint -> returns prose + parsed action + telemetry
    chat_resp = client.post(
        "/api/v1/chat",
        json={"message": "Recommend a laptop for travel", "use_finetuned": True},
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert chat_body["parsed_action"]["intent"] == "recommend"
    assert chat_body["telemetry"]["prompt_tokens"] == 48

    # FinOps simulator -> returns projected savings
    sim_resp = client.post(
        "/api/v1/finops/simulate",
        json={
            "conversations": 50_000,
            "turns_per_conv": 3.0,
            "fat_prompt_tokens": 1350.0,
            "lean_prompt_tokens": 55.0,
            "avg_completion_tokens": 85.0,
        },
    )
    assert sim_resp.status_code == 200
    sim_body = sim_resp.json()
    assert sim_body["prompt_token_reduction_pct"] > 90.0
    assert sim_body["cost_savings_vs_frontier_pct"] > 95.0


def test_cli_parses_all_subcommands_and_overrides() -> None:
    parser = build_parser()
    args_data = parser.parse_args(["data", "--seed", "7"])
    assert args_data.command == "data" and args_data.seed == 7

    args_train = parser.parse_args(
        ["train", "--epochs", "2", "--dpo-epochs", "1", "--no-dora", "--stage", "all"]
    )
    assert args_train.command == "train"
    assert args_train.epochs == 2.0
    assert args_train.dpo_epochs == 1.0
    assert args_train.no_dora is True
    assert args_train.stage == "all"

    assert parser.parse_args(["export"]).command == "export"
    assert parser.parse_args(["eval"]).command == "eval"
    assert parser.parse_args(["all"]).command == "all"


def test_cli_main_dispatches_all_commands(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from app import cli

    called: list[str] = []
    monkeypatch.setattr(cli, "_run_data", lambda seed: called.append(f"data:{seed}"))
    monkeypatch.setattr(cli, "_run_train", lambda args: (called.append("train"), tmp_path)[1])
    monkeypatch.setattr(cli, "_run_export", lambda ad: called.append("export"))
    monkeypatch.setattr(cli, "_run_eval", lambda: called.append("eval"))

    cli.main(["data", "--seed", "11"])
    cli.main(["train", "--stage", "sft"])
    cli.main(["export"])
    cli.main(["eval"])
    cli.main(["all"])
    assert called == [
        "data:11",
        "train",
        "export",
        "eval",
        "data:42",
        "train",
        "export",
        "eval",
    ]


def test_ollama_chat_client_parses_telemetry_and_raises_on_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from app.eval.agentic_runner import OllamaChatClient

    class _FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {
                "message": {"content": "Hello buyer!"},
                "prompt_eval_count": 42,
                "eval_count": 18,
                "prompt_eval_duration": 25_000_000,
                "eval_duration": 200_000_000,
                "total_duration": 230_000_000,
            }

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp())
    client = OllamaChatClient("http://localhost:11434")
    text, tel = client.chat("qwen2.5:0.5b-instruct-q8_0", [{"role": "user", "content": "hi"}])
    assert text == "Hello buyer!"
    assert tel.prompt_tokens == 42 and tel.completion_tokens == 18
    assert tel.tokens_per_sec == 90.0

    def _boom(*a, **kw):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", _boom)
    with pytest.raises(RuntimeError, match="Ollama chat failed"):
        client.chat("qwen2.5:0.5b-instruct-q8_0", [{"role": "user", "content": "hi"}])


def test_cli_stage_helpers_wire_paths_and_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import cli

    monkeypatch.setattr(cli.settings, "project_root", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "artifacts" / "sft_adapter").mkdir(parents=True)

    # _run_data writes real manifest into tmp_path/data
    cli._run_data(seed=42)
    assert (tmp_path / "data" / "dataset_manifest.json").exists()

    # _run_train delegates to run_sft, run_dpo, run_grpo
    seen: list[str] = []
    monkeypatch.setattr(cli, "run_sft", lambda *a, **kw: (seen.append("sft"), {"stage": "sft"})[1])
    monkeypatch.setattr(cli, "run_dpo", lambda *a, **kw: (seen.append("dpo"), {"stage": "dpo"})[1])
    monkeypatch.setattr(cli, "run_grpo", lambda *a, **kw: (seen.append("grpo"), {"stage": "grpo"})[1])
    parser = cli.build_parser()
    cli._run_train(parser.parse_args(["train", "--stage", "all"]))
    cli._run_train(parser.parse_args(["train", "--stage", "grpo"]))
    assert seen == ["sft", "dpo", "grpo"]

    # _run_export delegates to merge -> gguf -> deployer
    monkeypatch.setattr(cli, "merge_peft_adapter", lambda *a, **kw: tmp_path / "merged")
    monkeypatch.setattr(cli, "export_hf_to_gguf", lambda *a, **kw: tmp_path / "out.gguf")
    monkeypatch.setattr(cli.OllamaDeployer, "ensure_base_model", lambda self, tag: None)
    monkeypatch.setattr(cli.OllamaDeployer, "deploy_finetuned_model", lambda self, *a, **kw: None)
    monkeypatch.setattr(cli.OllamaDeployer, "list_models", lambda self: ["novagear-seller-ft:latest"])
    cli._run_export(tmp_path / "artifacts" / "sft_adapter")

    # _run_eval delegates to run_3arm_benchmark + write_benchmark_reports
    monkeypatch.setattr(
        cli,
        "run_3arm_benchmark",
        lambda **kw: {"arms": {}, "finops": {}},
    )
    monkeypatch.setattr(
        cli,
        "write_benchmark_reports",
        lambda res, out_dir: (out_dir / "benchmark_results.json", out_dir / "benchmark_report.md"),
    )
    cli._run_eval()


