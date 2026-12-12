"""Merge trained PEFT DoRA/rsLoRA adapter weights cleanly into base HuggingFace SafeTensors."""

from __future__ import annotations

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_peft_adapter(
    base_model_id: str,
    adapter_dir: Path,
    merged_output_dir: Path,
) -> Path:
    """Load base model in float16/bfloat16, merge PEFT adapter via merge_and_unload, and save."""
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")

    merged_output_dir.mkdir(parents=True, exist_ok=True)
    # Merge in float16/float32 on CPU for clean SafeTensors serialization compatible with GGUF Q8_0
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_output_dir), safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.save_pretrained(str(merged_output_dir))
    return merged_output_dir
