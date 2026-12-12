"""Stage 2: Direct Preference Optimization (DPO) on top of SFT PEFT adapter."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlflow
import torch
from datasets import load_dataset
from peft import PeftModel
from pydantic import BaseModel, ConfigDict
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from app.config import settings
from app.training.hardware import HardwareProfile, build_bnb_config, detect_hardware_profile
from app.training.sft_trainer import resolve_mlflow_tracking_uri


class DPOTrainParams(BaseModel):
    """Hyperparameters for Stage 2 DPO preference alignment."""

    model_config = ConfigDict(frozen=True)

    base_model_id: str = settings.base_model_id
    output_dir: str = str(settings.resolve_path(settings.artifacts_dir / "dpo_adapter"))
    epochs: float = settings.dpo_epochs
    max_steps: int = -1
    learning_rate: float = 1.5e-5
    beta: float = settings.dpo_beta
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    max_length: int = 384
    seed: int = settings.seed


def build_dpo_config(params: DPOTrainParams, profile: HardwareProfile) -> DPOConfig:
    """Construct TRL DPOConfig with Bradley-Terry preference beta and cosine decay."""
    use_bf16 = profile.torch_dtype_name == "bfloat16"
    return DPOConfig(
        output_dir=params.output_dir,
        num_train_epochs=params.epochs,
        max_steps=params.max_steps,
        per_device_train_batch_size=params.per_device_batch_size,
        per_device_eval_batch_size=params.per_device_batch_size,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        learning_rate=params.learning_rate,
        beta=params.beta,
        loss_type=["sigmoid", "sft"],
        loss_weights=[1.0, 0.5],
        lr_scheduler_type="cosine",
        warmup_steps=2,
        logging_steps=2,
        eval_strategy="epoch" if params.max_steps < 0 else "no",
        save_strategy="no",
        max_length=params.max_length,
        optim=profile.optimizer,
        bf16=use_bf16,
        use_cpu=(profile.device == "cpu"),
        dataloader_num_workers=0,
        seed=params.seed,
        report_to="none",
    )


def run_dpo(
    sft_adapter_dir: Path,
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    params: DPOTrainParams | None = None,
    force_cpu: bool = False,
) -> dict[str, Any]:
    """Execute Stage 2 PEFT reference-free DPO alignment on top of the SFT adapter."""
    cfg = params or DPOTrainParams(output_dir=str(output_dir))
    if str(output_dir) != cfg.output_dir:
        cfg = cfg.model_copy(update={"output_dir": str(output_dir)})
    output_dir.mkdir(parents=True, exist_ok=True)

    profile = detect_hardware_profile(force_cpu=force_cpu)
    if profile.device == "cpu":
        torch.set_num_threads(profile.num_cpu_threads)

    tokenizer = AutoTokenizer.from_pretrained(str(sft_adapter_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = build_bnb_config(profile)
    model_kwargs: dict[str, Any] = {"dtype": profile.torch_dtype()}
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_id, **model_kwargs)
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir), is_trainable=True)

    train_ds = load_dataset("json", data_files=str(train_path), split="train")
    val_ds = load_dataset("json", data_files=str(val_path), split="train")
    keep_cols = {"prompt", "chosen", "rejected"}
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])

    dpo_config = build_dpo_config(cfg, profile)
    # ref_model=None instructs TRL to toggle the PEFT adapter off for reference logprobs (zero RAM duplication)
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    tracking_uri = resolve_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    start_time = time.perf_counter()
    with mlflow.start_run(run_name="stage2_dpo_preference_alignment"):
        mlflow.log_params(
            {
                "stage": "dpo",
                "base_model_id": cfg.base_model_id,
                "sft_adapter_dir": str(sft_adapter_dir),
                "device": profile.device,
                "beta": cfg.beta,
                "epochs": cfg.epochs,
                "learning_rate": cfg.learning_rate,
                "reference_free_peft_toggle": True,
            }
        )
        train_result = trainer.train()
        eval_metrics = trainer.evaluate()
        duration_sec = round(time.perf_counter() - start_time, 2)

        mlflow.log_metrics(
            {
                "dpo_train_loss": float(train_result.training_loss),
                "dpo_eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
                "dpo_eval_rewards_margins": float(eval_metrics.get("eval_rewards/margins", 0.0)),
                "dpo_eval_rewards_accuracies": float(
                    eval_metrics.get("eval_rewards/accuracies", 0.0)
                ),
                "duration_sec": duration_sec,
            }
        )

    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary: dict[str, Any] = {
        "stage": "dpo",
        "base_model_id": cfg.base_model_id,
        "device": profile.device,
        "beta": cfg.beta,
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "global_steps": int(train_result.global_step),
        "train_loss": round(float(train_result.training_loss), 5),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 5),
        "eval_rewards_margin": round(float(eval_metrics.get("eval_rewards/margins", 0.0)), 5),
        "eval_rewards_accuracy": round(
            float(eval_metrics.get("eval_rewards/accuracies", 0.0)), 5
        ),
        "duration_sec": duration_sec,
        "adapter_dir": str(output_dir),
    }
    (output_dir / "dpo_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return summary
