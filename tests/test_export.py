"""Unit tests for weight merger, GGUF Q8_0 exporter, and Ollama Modelfile deployer."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
import pytest

from app.export.gguf_exporter import export_hf_to_gguf
from app.export.ollama_deployer import OllamaDeployer, render_modelfile


def test_render_modelfile_includes_from_chatml_template_and_stop_tokens() -> None:
    mf = render_modelfile("/models/gguf/novagear-seller-ft-q8_0.gguf", temperature=0.0)
    assert "FROM /models/gguf/novagear-seller-ft-q8_0.gguf" in mf
    assert "<|im_start|>" in mf
    assert "<|im_end|>" in mf
    assert "PARAMETER temperature 0.0" in mf
    assert 'PARAMETER stop "<|im_end|>"' in mf


def test_export_hf_to_gguf_invokes_converter_and_verifies_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()
    fake_script = tmp_path / "convert_hf_to_gguf.py"
    fake_script.write_text("# dummy converter\n", encoding="utf-8")
    out_gguf = tmp_path / "gguf" / "novagear-seller-ft-q8_0.gguf"

    captured_cmd: list[str] = []

    def _fake_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        out_gguf.parent.mkdir(parents=True, exist_ok=True)
        out_gguf.write_bytes(b"GGUF_FAKE_BINARY_CONTENT")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("app.export.gguf_exporter.ensure_converter_script", lambda _: fake_script)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    result = export_hf_to_gguf(merged_dir, out_gguf, outtype="q8_0")
    assert result == out_gguf
    assert "--outtype" in captured_cmd
    assert "q8_0" in captured_cmd

    # Missing output raises actionable RuntimeError
    empty_gguf = tmp_path / "gguf" / "empty.gguf"
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    with pytest.raises(RuntimeError, match="GGUF export failed"):
        export_hf_to_gguf(merged_dir, empty_gguf, outtype="q8_0")


def test_ollama_deployer_handles_unreachable_server_and_lists_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployer = OllamaDeployer(base_url="http://127.0.0.1:59998")

    def _fail_get(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", _fail_get)
    assert deployer.is_healthy() is False
    assert deployer.list_models() == []

    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(b"GGUF")
    mf_file = tmp_path / "Modelfile"
    with pytest.raises(RuntimeError, match="docker compose up -d ollama"):
        deployer.deploy_finetuned_model(gguf_file, mf_file)

    # Healthy mocked response
    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"models": [{"name": "qwen2.5:0.5b-instruct-q8_0"}, {"name": "novagear-seller-ft:latest"}]}

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResp())
    assert deployer.is_healthy() is True
    assert deployer.list_models() == ["qwen2.5:0.5b-instruct-q8_0", "novagear-seller-ft:latest"]

    # Happy-path deploy writes Modelfile and runs docker exec ollama create
    cmds: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: (cmds.append(cmd), subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr=""))[1],
    )
    deployer.ensure_base_model("qwen2.5:0.5b-instruct-q8_0")  # already present -> no pull
    deployer.ensure_base_model("other-tag:latest")  # missing -> pulls
    assert any("pull" in c for c in cmds)

    deployer.deploy_finetuned_model(gguf_file, mf_file, model_tag="novagear-seller-ft:latest")
    assert mf_file.exists()
    assert any("create" in c for c in cmds)


def test_merge_peft_adapter_validates_missing_dir(tmp_path: Path) -> None:
    from app.export.merger import merge_peft_adapter

    with pytest.raises(FileNotFoundError):
        merge_peft_adapter("Qwen/Qwen2.5-0.5B-Instruct", tmp_path / "missing", tmp_path / "out")

