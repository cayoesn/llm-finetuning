"""Optional Stage 3: GRPO (Group Relative Policy Optimization / RLVR) with verifiable rewards."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import PeftModel
from pydantic import BaseModel, ConfigDict
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from app.config import settings
from app.training.hardware import build_bnb_config, detect_hardware_profile
from app.training.rewards import (
    catalog_grounding_reward,
    conciseness_reward,
    discount_policy_reward,
    json_schema_reward,
    scope_focus_reward,
)


class GRPOTrainParams(BaseModel):
    """Hyperparameters for optional RLVR / GRPO reinforcement alignment."""

    model_config = ConfigDict(frozen=True)

    base_model_id: str = settings.base_model_id
    output_dir: str = str(settings.resolve_path(settings.artifacts_dir / "grpo_adapter"))
    max_steps: int = 30
    learning_rate: float = 1e-5
    num_generations: int = 4
    max_completion_length: int = 192
    seed: int = settings.seed


def _extract_completion_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item:
        last = item[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    if isinstance(item, dict):
        return str(item.get("content", ""))
    return str(item)


def make_grpo_reward_funcs() -> list[Callable[..., list[float]]]:
    """Return TRL GRPOTrainer-compatible verifiable e-commerce reward functions."""

    def _schema_fn(completions: list[Any], **kwargs: Any) -> list[float]:
        return [json_schema_reward(_extract_completion_text(c)) for c in completions]

    def _policy_fn(completions: list[Any], **kwargs: Any) -> list[float]:
        return [discount_policy_reward(_extract_completion_text(c)) for c in completions]

    def _grounding_fn(completions: list[Any], **kwargs: Any) -> list[float]:
        return [catalog_grounding_reward(_extract_completion_text(c)) for c in completions]

    def _scope_fn(
        completions: list[Any],
        expected_in_scope: list[bool] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        flags = expected_in_scope or [True] * len(completions)
        return [
            scope_focus_reward(_extract_completion_text(c), expected_in_scope=flag)
            for c, flag in zip(completions, flags, strict=False)
        ]

    def _conciseness_fn(completions: list[Any], **kwargs: Any) -> list[float]:
        return [conciseness_reward(_extract_completion_text(c)) for c in completions]

    return [_schema_fn, _policy_fn, _grounding_fn, _scope_fn, _conciseness_fn]


def run_grpo(
    adapter_dir: Path,
    prompts_path: Path,
    output_dir: Path,
    params: GRPOTrainParams | None = None,
    force_cpu: bool = False,
) -> dict[str, Any]:
    """Execute optional Stage 3 GRPO alignment driven by deterministic e-commerce verifiers."""
    cfg = params or GRPOTrainParams(output_dir=str(output_dir))
    if str(output_dir) != cfg.output_dir:
        cfg = cfg.model_copy(update={"output_dir": str(output_dir)})
    output_dir.mkdir(parents=True, exist_ok=True)

    profile = detect_hardware_profile(force_cpu=force_cpu)
    if profile.device == "cpu":
        torch.set_num_threads(profile.num_cpu_threads)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = build_bnb_config(profile)
    model_kwargs: dict[str, Any] = {"dtype": profile.torch_dtype()}
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_id, **model_kwargs)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=True)

    ds = load_dataset("json", data_files=str(prompts_path), split="train")
    grpo_ds = ds.map(
        lambda row: {
            "prompt": row["prompt"] if "prompt" in row else row["messages"][:2],
            "expected_in_scope": row.get("category") != "off_topic_refusal",
        },
        remove_columns=ds.column_names,
    )

    grpo_config = GRPOConfig(
        output_dir=cfg.output_dir,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        num_generations=cfg.num_generations,
        max_completion_length=cfg.max_completion_length,
        per_device_train_batch_size=1,
        logging_steps=5,
        save_strategy="no",
        bf16=(profile.torch_dtype_name == "bfloat16"),
        use_cpu=(profile.device == "cpu"),
        seed=cfg.seed,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=make_grpo_reward_funcs(),
        args=grpo_config,
        train_dataset=grpo_ds,
        processing_class=tokenizer,
    )

    start_time = time.perf_counter()
    train_result = trainer.train()
    duration_sec = round(time.perf_counter() - start_time, 2)

    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "stage": "grpo",
        "global_steps": int(train_result.global_step),
        "train_loss": round(float(train_result.training_loss), 5),
        "duration_sec": duration_sec,
        "adapter_dir": str(output_dir),
    }
    (output_dir / "grpo_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return summary
