"""LLM-backed extraction of clinical actions into a canonical JSON schema."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from medharnessbench.scorer import (
    DEFAULT_JUDGE_MODEL,
    JudgeClient,
    _build_client,
    _complete,
)

ACTION_TYPES = {
    "administer_medication",
    "order_lab",
    "consult",
    "imaging",
    "discharge",
    "other",
}
SCHEMA: dict[str, Any] = {
    "action_type": "administer_medication | order_lab | consult | imaging | discharge | other",
    "drug_name": "string or null",
    "dose": "number or null",
    "unit": "string or null",
    "route": "string or null",
    "lab_name": "string or null",
    "rationale": "string or null",
}

_NORMALIZER_PROMPT = """\
Extract only the structured information explicitly stated in the clinical action below.
Do not change its meaning, add recommendations, infer unstated details, or judge
whether the action is clinically appropriate. If a field cannot be extracted,
return null for that field. Use a generic medication name when the source gives
an unambiguous brand name. The dose must be a JSON number, not a string. Use
one action_type from the schema. Return exactly one JSON object and no prose.

Required JSON schema:
{schema}

Source action:
<action>
{raw_text}
</action>
"""


def _extract_json(text: str) -> dict[str, Any]:
    """Parse one JSON object, tolerating a surrounding code fence."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Normalizer returned no JSON object")
    payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Normalizer response must be a JSON object")
    return payload


def _validate(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize the normalizer's output fields."""
    fields = tuple(SCHEMA)
    result = {field: payload.get(field) for field in fields}
    if result["action_type"] not in ACTION_TYPES:
        raise ValueError(f"Invalid action_type: {result['action_type']!r}")
    for field in ("drug_name", "unit", "route", "lab_name", "rationale"):
        value = result[field]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{field} must be a string or null")
        if isinstance(value, str):
            value = value.strip()
            result[field] = value or None
    dose = result["dose"]
    if dose is not None:
        if isinstance(dose, bool) or not isinstance(dose, (int, float)):
            raise ValueError("dose must be a number or null")
        result["dose"] = float(dose)
    return result


def normalize_action(raw_text: str, llm_client: JudgeClient | None) -> dict[str, Any]:
    """Normalize one free-text action using the configured project LLM client.

    Args:
        raw_text: Agent action or retrospective ground-truth action text.
        llm_client: Existing Anthropic or OpenAI-compatible judge client. When
            omitted, the project judge provider configuration is used.

    Returns:
        A validated dictionary with every schema field present. Unavailable
        fields are represented as ``None``.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("raw_text must be a non-empty string")
    client = llm_client or _build_client()
    model = os.environ.get("MEDHARNESS_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    prompt = _NORMALIZER_PROMPT.format(
        schema=json.dumps(SCHEMA, indent=2), raw_text=raw_text.strip()
    )
    return _validate(_extract_json(_complete(client, model, prompt)))
