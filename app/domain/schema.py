"""Structured sales action output contract and resilient JSON parser."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SalesIntent = Literal[
    "recommend",
    "recommend_bundle",
    "handle_objection",
    "enforce_policy",
    "prepare_checkout",
    "refuse_off_topic",
]

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class SalesAction(BaseModel):
    """Machine-verifiable commercial action emitted at the end of every seller turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    intent: SalesIntent
    recommended_skus: list[str] = Field(default_factory=list)
    coupon_applied: str | None = None
    discount_pct: int = Field(default=0, ge=0, le=100)
    in_scope: bool = True


def format_sales_response(prose: str, action: SalesAction) -> str:
    """Format concise persuasive sales prose with the canonical fenced JSON action block."""
    payload = json.dumps(action.model_dump(), ensure_ascii=True, separators=(", ", ": "))
    return f"{prose.strip()}\n\n```json\n{payload}\n```"


def extract_sales_action(text: str) -> SalesAction | None:
    """Extract and validate the final fenced JSON SalesAction block without raising."""
    if not text:
        return None
    matches = _FENCED_JSON_RE.findall(text)
    for raw_json in reversed(matches):
        try:
            data = json.loads(raw_json)
            if isinstance(data, dict):
                return SalesAction.model_validate(data)
        except (ValueError, ValidationError):
            continue
    return None
