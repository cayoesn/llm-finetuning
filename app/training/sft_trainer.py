"""Stage 1: Supervised Fine-Tuning (DoRA + rsLoRA All-Linear + NEFTune + Completion-Only Loss)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import mlflow
import torch
from datasets import load_dataset
from pydantic import BaseModel, ConfigDict
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from app.config import settings
from app.training.hardware import (
    HardwareProfile,
    build_bnb_config,
    build_lora_config,
    detect_hardware_profile,
)

# Qwen2.5 ChatML template with explicit {% generation %} tags for TRL assistant_only_loss masking.
QWEN_ASSISTANT_ONLY_CHAT_TEMPLATE: str = (
    "{%- for message in messages %}"
    "{%- if message['role'] == 'system' %}"
    "<|im_start|>system\n{{ message['content'] }}<|im_end|>\n"
    "{%- elif message['role'] == 'user' %}"
    "<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
    "{%- elif message['role'] == 'assistant' %}"
    "<|im_start|>assistant\n{% generation %}{{ message['content'] }}<|im_end|>{% endgeneration %}\n"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class SFTTrainParams(BaseModel):
    """Hyperparameters for Stage 1 SFT."""

    model_config = ConfigDict(frozen=True)

    base_model_id: str = settings.base_model_id
    output_dir: str = str(settings.resolve_path(settings.artifacts_dir / "sft_adapter"))
    epochs: float = settings.sft_epochs
    max_steps: int = -1
    learning_rate: float = settings.sft_learning_rate
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_length: int = settings.max_seq_length
    lora_r: int = settings.lora_r
    lora_alpha: int = settings.lora_alpha
    lora_dropout: float = settings.lora_dropout
    use_dora: bool = True
    use_rslora: bool = True
    neftune_noise_alpha: float = settings.neftune_noise_alpha
    seed: int = settings.seed


def resolve_mlflow_tracking_uri(
    configured_uri: str | None = None,
    fallback_dir: Path | None = None,
) -> str:
    """Return configured HTTP MLflow URI if reachable, else a local sqlite:/// tracking store."""
    uri = (configured_uri or settings.mlflow_tracking_uri or "").strip()
    if uri.startswith(("http://", "https://")):
        try:
            resp = httpx.get(f"{uri.rstrip('/')}/health", timeout=1.0)
            if resp.status_code < 500:
                return uri
        except httpx.HTTPError:
            pass
    elif uri.startswith(("sqlite://", "file://")):
        return uri

    target_dir = fallback_dir or settings.resolve_path(Path("mlruns"))
    target_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(target_dir.resolve() / 'mlflow.db')}"


def build_sft_config(params: SFTTrainParams, profile: HardwareProfile) -> SFTConfig:
    """Construct TRL SFTConfig with NEFTune, cosine LR schedule, and assistant-only loss."""
    use_bf16 = profile.torch_dtype_name == "bfloat16"
    return SFTConfig(
        output_dir=params.output_dir,
        num_train_epochs=params.epochs,
        max_steps=params.max_steps,
        per_device_train_batch_size=params.per_device_batch_size,
        per_device_eval_batch_size=params.per_device_batch_size,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        learning_rate=params.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        max_length=params.max_length,
        assistant_only_loss=True,
        neftune_noise_alpha=params.neftune_noise_alpha,
        optim=profile.optimizer,
        bf16=use_bf16,
        use_cpu=(profile.device == "cpu"),
        gradient_checkpointing=(profile.device == "cuda"),
        dataloader_num_workers=0,
        seed=params.seed,
        report_to="none",
    )


def run_sft(
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    params: SFTTrainParams | None = None,
    force_cpu: bool = False,
) -> dict[str, Any]:
    """Execute real Stage 1 SFT with DoRA/rsLoRA, NEFTune, Completion-Only loss, and MLflow."""
    cfg = params or SFTTrainParams(output_dir=str(output_dir))
    if str(output_dir) != cfg.output_dir:
        cfg = cfg.model_copy(update={"output_dir": str(output_dir)})
    output_dir.mkdir(parents=True, exist_ok=True)

    profile = detect_hardware_profile(force_cpu=force_cpu, use_dora=cfg.use_dora)
    if profile.device == "cpu":
        torch.set_num_threads(profile.num_cpu_threads)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = QWEN_ASSISTANT_ONLY_CHAT_TEMPLATE

    bnb_config = build_bnb_config(profile)
    model_kwargs: dict[str, Any] = {"dtype": profile.torch_dtype()}
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(cfg.base_model_id, **model_kwargs)
    model.config.use_cache = False

    peft_config = build_lora_config(
        r=cfg.lora_r,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        use_dora=cfg.use_dora,
        use_rslora=cfg.use_rslora,
    )

    train_ds = load_dataset("json", data_files=str(train_path), split="train")
    val_ds = load_dataset("json", data_files=str(val_path), split="train")
    # Keep only the messages column expected by SFTTrainer
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c != "messages"])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c != "messages"])

    sft_config = build_sft_config(cfg, profile)
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    trainable_ratio = round(100.0 * trainable_params / max(1, total_params), 4)

    tracking_uri = resolve_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    start_time = time.perf_counter()
    with mlflow.start_run(run_name="stage1_sft_dora_rslora"):
        mlflow.log_params(
            {
                "stage": "sft",
                "base_model_id": cfg.base_model_id,
                "device": profile.device,
                "use_qlora_4bit": profile.use_qlora_4bit,
                "use_dora": cfg.use_dora,
                "use_rslora": cfg.use_rslora,
                "lora_r": cfg.lora_r,
                "lora_alpha": cfg.lora_alpha,
                "neftune_noise_alpha": cfg.neftune_noise_alpha,
                "assistant_only_loss": True,
                "epochs": cfg.epochs,
                "learning_rate": cfg.learning_rate,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_ratio_pct": trainable_ratio,
            }
        )
        train_result = trainer.train()
        eval_metrics = trainer.evaluate()
        duration_sec = round(time.perf_counter() - start_time, 2)

        mlflow.log_metrics(
            {
                "train_loss": float(train_result.training_loss),
                "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
                "duration_sec": duration_sec,
            }
        )

    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary: dict[str, Any] = {
        "stage": "sft",
        "base_model_id": cfg.base_model_id,
        "device": profile.device,
        "use_dora": cfg.use_dora,
        "use_rslora": cfg.use_rslora,
        "neftune_noise_alpha": cfg.neftune_noise_alpha,
        "assistant_only_loss": True,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_ratio_pct": trainable_ratio,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "global_steps": int(train_result.global_step),
        "train_loss": round(float(train_result.training_loss), 5),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 5),
        "duration_sec": duration_sec,
        "adapter_dir": str(output_dir),
    }
    (output_dir / "sft_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return summary
