"""Ollama Modelfile rendering and Dockerized Ollama registration for strict Q8_0 parity."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx

from app.config import settings

QWEN25_OLLAMA_TEMPLATE = """{{- if .Suffix }}<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>
{{- else if .Messages }}
{{- if or .System .Tools }}<|im_start|>system
{{- if .System }}
{{ .System }}
{{- end }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}{{ if not $last }}<|im_end|>
{{ end }}
{{- end }}
{{- if and $last (ne .Role "assistant") }}<|im_start|>assistant
{{ end }}
{{- end }}
{{- else }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}"""


def render_modelfile(gguf_path_in_container: str, temperature: float = 0.0) -> str:
    """Render an Ollama Modelfile using Qwen2.5's exact ChatML template and stop tokens."""
    return (
        f"FROM {gguf_path_in_container}\n\n"
        f'TEMPLATE """{QWEN25_OLLAMA_TEMPLATE}"""\n\n'
        f"PARAMETER temperature {temperature}\n"
        "PARAMETER top_p 1.0\n"
        "PARAMETER num_ctx 4096\n"
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
    )


class OllamaDeployer:
    """Manages model registration and health checks against Dockerized Ollama."""

    def __init__(
        self,
        base_url: str = settings.ollama_base_url,
        container_name: str = settings.ollama_container_name,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.container_name = container_name

    def is_healthy(self) -> bool:
        """Return True iff Ollama HTTP server responds to /api/tags."""
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        """Return names of all models currently registered in Ollama."""
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            return [str(m["name"]) for m in data.get("models", []) if "name" in m]
        except httpx.HTTPError:
            return []

    def ensure_base_model(self, tag: str = settings.ollama_base_model) -> None:
        """Pull the Q8_0 base model into Ollama if not already registered."""
        if not self.is_healthy():
            raise RuntimeError(
                f"Ollama is unreachable at {self.base_url}. Run `docker compose up -d ollama` first."
            )
        if tag in self.list_models():
            return
        proc = subprocess.run(
            ["docker", "exec", self.container_name, "ollama", "pull", tag],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to pull base model '{tag}': {proc.stderr.strip()}")

    def deploy_finetuned_model(
        self,
        gguf_host_path: Path,
        modelfile_host_path: Path,
        *,
        model_tag: str = settings.ollama_finetuned_model,
        container_mount_root: str = "/models",
    ) -> None:
        """Write Modelfile and register the fine-tuned Q8_0 GGUF model in Dockerized Ollama."""
        if not self.is_healthy():
            raise RuntimeError(
                f"Ollama is unreachable at {self.base_url}. Run `docker compose up -d ollama` first."
            )
        if not gguf_host_path.exists():
            raise FileNotFoundError(f"GGUF file not found: {gguf_host_path}")

        modelfile_host_path.parent.mkdir(parents=True, exist_ok=True)
        # Artifacts directory is mounted at /models inside the Ollama container
        gguf_in_container = f"{container_mount_root}/gguf/{gguf_host_path.name}"
        mf_in_container = f"{container_mount_root}/ollama/{modelfile_host_path.name}"

        modelfile_host_path.write_text(
            render_modelfile(gguf_in_container, temperature=0.0), encoding="utf-8"
        )

        proc = subprocess.run(
            [
                "docker",
                "exec",
                self.container_name,
                "ollama",
                "create",
                model_tag,
                "-f",
                mf_in_container,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to register Ollama model '{model_tag}': {proc.stderr.strip() or proc.stdout.strip()}"
            )
