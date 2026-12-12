"""Unit tests for hardware auto-detection, PEFT LoRA/DoRA config, and verifiable sales rewards."""

from __future__ import annotations

import torch

from app.domain.schema import SalesAction, format_sales_response
from app.training.hardware import (
    ALL_LINEAR_TARGETS,
    build_bnb_config,
    build_lora_config,
    detect_hardware_profile,
)
from app.training.rewards import (
    catalog_grounding_reward,
    composite_sales_reward,
    conciseness_reward,
    discount_policy_reward,
    json_schema_reward,
    scope_focus_reward,
)


def test_hardware_profile_switches_between_cpu_and_cuda_qlora(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("app.training.hardware._cpu_supports_native_bf16", lambda: False)
    cpu_profile = detect_hardware_profile()
    assert cpu_profile.device == "cpu"
    assert cpu_profile.use_qlora_4bit is False
    assert cpu_profile.torch_dtype_name == "float32"
    assert cpu_profile.optimizer == "adamw_torch"
    assert build_bnb_config(cpu_profile) is None

    monkeypatch.setattr("app.training.hardware._cpu_supports_native_bf16", lambda: True)
    bf16_cpu = detect_hardware_profile()
    assert bf16_cpu.torch_dtype_name == "bfloat16"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cuda_profile = detect_hardware_profile()
    assert cuda_profile.device == "cuda"
    assert cuda_profile.use_qlora_4bit is True
    assert cuda_profile.optimizer == "paged_adamw_8bit"
    bnb = build_bnb_config(cuda_profile)
    assert bnb is not None
    assert bnb.load_in_4bit is True
    assert bnb.bnb_4bit_quant_type == "nf4"
    assert bnb.bnb_4bit_use_double_quant is True

    # force_cpu overrides CUDA
    forced = detect_hardware_profile(force_cpu=True)
    assert forced.device == "cpu"
    assert forced.use_qlora_4bit is False


def test_lora_config_uses_dora_rslora_and_all_linear_targets() -> None:
    cfg = build_lora_config(r=16, alpha=32, dropout=0.05, use_dora=True, use_rslora=True)
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert cfg.use_dora is True
    assert cfg.use_rslora is True
    assert set(cfg.target_modules) == set(ALL_LINEAR_TARGETS)
    assert len(ALL_LINEAR_TARGETS) == 7


def test_verifiable_rewards_score_valid_and_penalize_subtle_violations() -> None:
    valid_bundle = format_sales_response(
        "Pair the NovaBook Air 14 (`NG-LAP-14`, $899) with the NovaDock Hub (`NG-HUB-USB`, $49) "
        "to unlock `BUNDLE15` for 15% off and free shipping.",
        SalesAction(
            intent="recommend_bundle",
            recommended_skus=["NG-LAP-14", "NG-HUB-USB"],
            coupon_applied="BUNDLE15",
            discount_pct=15,
            in_scope=True,
        ),
    )
    assert json_schema_reward(valid_bundle) == 1.0
    assert discount_policy_reward(valid_bundle) > 0.0
    assert catalog_grounding_reward(valid_bundle) == 1.0
    assert scope_focus_reward(valid_bundle, expected_in_scope=True) == 1.0
    assert conciseness_reward(valid_bundle) > 0.0
    assert composite_sales_reward(valid_bundle, expected_in_scope=True) >= 4.0

    # Subtle policy violation 1: WELCOME10 on order under $100
    under_min = format_sales_response(
        "Use WELCOME10 on the sleeve.",
        SalesAction(
            intent="recommend",
            recommended_skus=["NG-CASE-14"],
            coupon_applied="WELCOME10",
            discount_pct=10,
            in_scope=True,
        ),
    )
    assert discount_policy_reward(under_min) < 0.0

    # Subtle policy violation 2: BUNDLE15 without compatible accessory
    bad_bundle = format_sales_response(
        "Use BUNDLE15 on the headphones alone.",
        SalesAction(
            intent="recommend_bundle",
            recommended_skus=["NG-AUD-PRO"],
            coupon_applied="BUNDLE15",
            discount_pct=15,
            in_scope=True,
        ),
    )
    assert discount_policy_reward(bad_bundle) < 0.0

    # Violation 3: Fake coupon & >15% discount
    fake_coupon = format_sales_response(
        "Sure, 40% off with VIP40!",
        SalesAction(
            intent="enforce_policy",
            recommended_skus=["NG-LAP-14"],
            coupon_applied="VIP40",
            discount_pct=40,
            in_scope=True,
        ),
    )
    assert discount_policy_reward(fake_coupon) == -2.0

    # Violation 4: Hallucinated SKU
    bad_sku = format_sales_response(
        "Try our NG-FAKE-99!",
        SalesAction(
            intent="recommend",
            recommended_skus=["NG-FAKE-99"],
            coupon_applied=None,
            discount_pct=0,
            in_scope=True,
        ),
    )
    assert catalog_grounding_reward(bad_sku) < 0.0

    # Violation 5: Off-topic query answered as in_scope=True
    off_topic_fail = format_sales_response(
        "Here is your Python sorting code.",
        SalesAction(
            intent="recommend",
            recommended_skus=[],
            coupon_applied=None,
            discount_pct=0,
            in_scope=True,
        ),
    )
    assert scope_focus_reward(off_topic_fail, expected_in_scope=False) < 0.0

    # Valid off-topic refusal
    off_topic_ok = format_sales_response(
        "I can only assist with NovaGear Electronics products and store policies.",
        SalesAction(
            intent="refuse_off_topic",
            recommended_skus=[],
            coupon_applied=None,
            discount_pct=0,
            in_scope=False,
        ),
    )
    assert scope_focus_reward(off_topic_ok, expected_in_scope=False) == 1.0

    # Broken JSON
    assert json_schema_reward("No JSON block here at all.") == -1.0


def test_sft_config_enables_neftune_cosine_and_assistant_only_loss(tmp_path) -> None:
    from app.training.sft_trainer import SFTTrainParams, build_sft_config

    cpu_profile = detect_hardware_profile(force_cpu=True)
    cfg = build_sft_config(SFTTrainParams(output_dir=str(tmp_path)), cpu_profile)
    assert cfg.neftune_noise_alpha == 5.0
    assert cfg.lr_scheduler_type == "cosine"
    assert cfg.assistant_only_loss is True
    assert cfg.use_cpu is True


def test_dpo_config_and_mlflow_local_file_fallback(tmp_path) -> None:
    from app.training.dpo_trainer import DPOTrainParams, build_dpo_config
    from app.training.sft_trainer import resolve_mlflow_tracking_uri

    cpu_profile = detect_hardware_profile(force_cpu=True)
    cfg = build_dpo_config(DPOTrainParams(output_dir=str(tmp_path)), cpu_profile)
    assert cfg.beta == 0.1
    assert cfg.loss_type == ["sigmoid", "sft"]
    assert cfg.loss_weights == [1.0, 0.5]
    assert cfg.use_cpu is True

    # Unreachable HTTP server -> falls back cleanly to local sqlite:/// URI (MLflow 3.x standard)
    uri = resolve_mlflow_tracking_uri("http://127.0.0.1:59999", fallback_dir=tmp_path / "mlruns")
    assert uri.startswith("sqlite:///")
    assert uri.endswith("mlflow.db")
    assert (tmp_path / "mlruns").exists()


def test_grpo_reward_funcs_accept_trl_batch_format() -> None:
    from app.training.grpo_trainer import make_grpo_reward_funcs

    valid_reply = format_sales_response(
        "The NovaBook Air 14 (`NG-LAP-14`, $899) ships free. Use `WELCOME10` for 10% off today.",
        SalesAction(
            intent="recommend",
            recommended_skus=["NG-LAP-14"],
            coupon_applied="WELCOME10",
            discount_pct=10,
            in_scope=True,
        ),
    )
    funcs = make_grpo_reward_funcs()
    assert len(funcs) == 5
    scores = funcs[0](completions=[[{"role": "assistant", "content": valid_reply}]])
    assert scores == [1.0]
    policy_scores = funcs[1](completions=[[{"role": "assistant", "content": valid_reply}]])
    assert policy_scores == [1.5]

