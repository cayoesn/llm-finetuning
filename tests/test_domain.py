"""Tests for NovaGear Electronics domain catalog, schema parsing, and prompts."""

from __future__ import annotations

from app.config import Settings
from app.domain.catalog import (
    CATALOG,
    COUPONS,
    FREE_SHIPPING_THRESHOLD,
    MAX_DISCOUNT_PCT,
    RETURN_WINDOW_DAYS,
    STANDARD_SHIPPING_FEE,
    is_compatible_bundle,
    validate_coupon,
)
from app.domain.prompts import FAT_SYSTEM_PROMPT, LEAN_SYSTEM_PROMPT
from app.domain.schema import SalesAction, extract_sales_action, format_sales_response


def test_settings_defaults_enforce_strict_q8_0_parity() -> None:
    cfg = Settings()
    assert cfg.base_model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.ollama_base_model == "qwen2.5:0.5b-instruct-q8_0"
    assert cfg.ollama_finetuned_model == "novagear-seller-ft:latest"
    assert cfg.gguf_outtype == "q8_0"


def test_catalog_has_six_skus_and_two_valid_coupons() -> None:
    assert set(CATALOG.keys()) == {
        "NG-LAP-14",
        "NG-AUD-PRO",
        "NG-MON-27",
        "NG-HUB-USB",
        "NG-CASE-14",
        "NG-STAND-PRO",
    }
    assert set(COUPONS.keys()) == {"WELCOME10", "BUNDLE15"}
    assert MAX_DISCOUNT_PCT == 15
    assert FREE_SHIPPING_THRESHOLD == 150
    assert STANDARD_SHIPPING_FEE == 12
    assert RETURN_WINDOW_DAYS == 30


def test_is_compatible_bundle_checks_core_and_matching_accessory() -> None:
    assert is_compatible_bundle(["NG-LAP-14", "NG-HUB-USB"]) is True
    assert is_compatible_bundle(["NG-LAP-14", "NG-CASE-14"]) is True
    assert is_compatible_bundle(["NG-MON-27", "NG-STAND-PRO"]) is True
    assert is_compatible_bundle(["NG-AUD-PRO", "NG-STAND-PRO"]) is True
    assert is_compatible_bundle(["NG-AUD-PRO", "NG-CASE-14"]) is False
    assert is_compatible_bundle(["NG-LAP-14"]) is False
    assert is_compatible_bundle(["NG-HUB-USB", "NG-CASE-14"]) is False


def test_validate_coupon_enforces_bundle_threshold_and_cap() -> None:
    assert validate_coupon("WELCOME10", ["NG-LAP-14"], 10)[0] is True
    assert validate_coupon("WELCOME10", ["NG-CASE-14"], 10)[0] is False  # < $100
    assert validate_coupon("BUNDLE15", ["NG-LAP-14", "NG-HUB-USB"], 15)[0] is True
    assert validate_coupon("BUNDLE15", ["NG-LAP-14"], 15)[0] is False  # missing accessory
    assert validate_coupon("BUNDLE15", ["NG-AUD-PRO", "NG-CASE-14"], 15)[0] is False  # incompatible
    assert validate_coupon("VIP50", ["NG-LAP-14"], 50)[0] is False  # fake coupon
    assert validate_coupon(None, ["NG-LAP-14"], 20)[0] is False  # > 15% without coupon
    assert validate_coupon(None, ["NG-LAP-14"], 0)[0] is True
    assert validate_coupon("WELCOME10", ["NG-LAP-14"], 15)[0] is False  # wrong pct for WELCOME10


def test_extract_sales_action_handles_valid_multiple_and_malformed_json() -> None:
    action = SalesAction(
        intent="recommend_bundle",
        recommended_skus=["NG-LAP-14", "NG-HUB-USB"],
        coupon_applied="BUNDLE15",
        discount_pct=15,
        in_scope=True,
    )
    formatted = format_sales_response("Great laptop bundle!", action)
    parsed = extract_sales_action(formatted)
    assert parsed == action

    # Multiple fenced blocks: should return the last valid block
    multi = (
        'Example:\n```json\n{"broken": true}\n```\n'
        "Final recommendation:\n"
        '```json\n{"intent": "enforce_policy", "recommended_skus": ["NG-MON-27"], '
        '"coupon_applied": "WELCOME10", "discount_pct": 10, "in_scope": true}\n```'
    )
    parsed_multi = extract_sales_action(multi)
    assert parsed_multi is not None
    assert parsed_multi.intent == "enforce_policy"
    assert parsed_multi.coupon_applied == "WELCOME10"

    # Malformed trailing comma / unclosed fence / missing required keys -> None (no crash)
    assert extract_sales_action('```json\n{"intent": "recommend",}\n```') is None
    assert extract_sales_action("Just plain text without any JSON block.") is None
    assert extract_sales_action('```json\n{"intent": "unknown_enum"}\n```') is None


def test_fat_prompt_is_dramatically_longer_than_lean_prompt() -> None:
    lean_words = len(LEAN_SYSTEM_PROMPT.split())
    fat_words = len(FAT_SYSTEM_PROMPT.split())
    assert lean_words <= 45
    assert fat_words >= 12 * lean_words
    assert "WELCOME10" in FAT_SYSTEM_PROMPT and "BUNDLE15" in FAT_SYSTEM_PROMPT
    assert "NG-LAP-14" not in LEAN_SYSTEM_PROMPT
    assert "WELCOME10" not in LEAN_SYSTEM_PROMPT
