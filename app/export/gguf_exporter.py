"""Pure-Python HuggingFace SafeTensors -> GGUF Q8_0 conversion via llama.cpp converter."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import httpx

LLAMA_CPP_CONVERTER_TAG = "b4800"
LLAMA_CPP_CONVERTER_URL = (
    f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_CPP_CONVERTER_TAG}/convert_hf_to_gguf.py"
)


def ensure_converter_script(cache_dir: Path) -> Path:
    """Download and cache pinned standalone llama.cpp convert_hf_to_gguf.py if not already present."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    script_path = cache_dir / f"convert_hf_to_gguf_{LLAMA_CPP_CONVERTER_TAG}.py"
    if script_path.exists() and script_path.stat().st_size > 10_000:
        return script_path

    resp = httpx.get(LLAMA_CPP_CONVERTER_URL, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    script_path.write_bytes(resp.content)
    return script_path


def export_hf_to_gguf(
    merged_model_dir: Path,
    output_gguf_path: Path,
    *,
    outtype: str = "q8_0",
    cache_dir: Path | None = None,
) -> Path:
    """Convert merged HuggingFace model directory directly into a Q8_0 GGUF binary."""
    if not merged_model_dir.exists():
        raise FileNotFoundError(f"Merged HF model directory not found: {merged_model_dir}")

    output_gguf_path.parent.mkdir(parents=True, exist_ok=True)
    script_path = ensure_converter_script(cache_dir or output_gguf_path.parent / "_tools")

    cmd = [
        sys.executable,
        str(script_path),
        str(merged_model_dir),
        "--outfile",
        str(output_gguf_path),
        "--outtype",
        outtype,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"GGUF export failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    if not output_gguf_path.exists() or output_gguf_path.stat().st_size == 0:
        raise RuntimeError(
            f"GGUF export failed: expected non-empty output file at {output_gguf_path}"
        )
    return output_gguf_path
