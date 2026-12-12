"""Hardware auto-detection (CPU vs. CUDA 4-bit NF4 QLoRA) and DoRA/rsLoRA PEFT config."""

from __future__ import annotations

import os
from typing import Literal

import torch
from peft import LoraConfig, TaskType
from pydantic import BaseModel, ConfigDict
from transformers import BitsAndBytesConfig

ALL_LINEAR_TARGETS: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class HardwareProfile(BaseModel):
    """Resolved compute profile governing precision, quantization, and optimizer selection."""

    model_config = ConfigDict(frozen=True)

    device: Literal["cuda", "cpu"]
    use_qlora_4bit: bool
    torch_dtype_name: Literal["bfloat16", "float32"]
    optimizer: str
    num_cpu_threads: int
    use_dora: bool

    def torch_dtype(self) -> torch.dtype:
        """Return the concrete torch.dtype for model initialization."""
        return torch.bfloat16 if self.torch_dtype_name == "bfloat16" else torch.float32


def _cpu_supports_native_bf16() -> bool:
    """Return True iff host Linux CPU advertises native AVX-512 BF16 or AMX BF16 instructions."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            info = f.read().lower()
        return ("avx512_bf16" in info) or ("amx_bf16" in info)
    except OSError:
        return False


def detect_hardware_profile(
    *,
    force_cpu: bool = False,
    use_dora: bool = True,
) -> HardwareProfile:
    """Auto-detect CUDA GPU (enabling 4-bit NF4 QLoRA) vs. local CPU execution."""
    cpu_count = os.cpu_count() or 4
    tuned_threads = max(1, min(cpu_count, 8))

    if not force_cpu and torch.cuda.is_available():
        return HardwareProfile(
            device="cuda",
            use_qlora_4bit=True,
            torch_dtype_name="bfloat16",
            optimizer="paged_adamw_8bit",
            num_cpu_threads=tuned_threads,
            use_dora=use_dora,
        )

    cpu_dtype: Literal["bfloat16", "float32"] = (
        "bfloat16" if _cpu_supports_native_bf16() else "float32"
    )
    return HardwareProfile(
        device="cpu",
        use_qlora_4bit=False,
        torch_dtype_name=cpu_dtype,
        optimizer="adamw_torch",
        num_cpu_threads=tuned_threads,
        use_dora=use_dora,
    )


def build_bnb_config(profile: HardwareProfile) -> BitsAndBytesConfig | None:
    """Build 4-bit NF4 double-quantized QLoRA config when CUDA QLoRA is enabled."""
    if not profile.use_qlora_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=profile.torch_dtype(),
    )


def build_lora_config(
    *,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    use_dora: bool = True,
    use_rslora: bool = True,
) -> LoraConfig:
    """Build SOTA PEFT LoRA config targeting all 7 transformer linear layers with DoRA + rsLoRA."""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        use_dora=use_dora,
        use_rslora=use_rslora,
        target_modules=list(ALL_LINEAR_TARGETS),
    )
