"""Explicit historical-GT inputs for the MCQ track, separate from agent views.

Only earlier turns expose retrospective actions. Current-turn and future keys
remain evaluator-only. Structural checks are not a semantic leakage detector or
an OS sandbox; nested observations still rely on the trusted Episode sanitizer.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from medharnessbench.episode import Episode
from medharnessbench.mcq_protocol import fingerprint, turn_id, validate_questions

CONTEXT_VERSION = "mcq-history-context-v1"
_TURN_FIELDS = {
    "turn_id",
    "timestamp",
    "time_since_admit_hours",
    "turn_type",
    "decision_point",
    "available_data",
}
_CONTEXT_FIELDS = {
    "demographics": {"age", "sex"},
    "admission": {"admission_type", "admission_location"},
}


def _exact_fields(value: Any, fields: set[str], name: str) -> None:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} must contain exactly {sorted(fields)}")


def _validate_turn(value: Any) -> tuple[int, float]:
    _exact_fields(value, _TURN_FIELDS, "safe turn")
    tid = turn_id(value["turn_id"])
    hours = value["time_since_admit_hours"]
    if type(hours) not in {int, float} or not math.isfinite(hours) or hours < 0:
        raise ValueError(f"turn {tid}: cutoff must be finite nonnegative hours")
    if value["timestamp"] is not None and not isinstance(value["timestamp"], str):
        raise ValueError(f"turn {tid}: timestamp must be a string or null")
    for field in ("turn_type", "decision_point"):
        if value[field] is not None and not isinstance(value[field], str):
            raise ValueError(f"turn {tid}: {field} must be a string or null")
    if value["turn_type"] in {"discharge", "discharge_planning"}:
        raise ValueError(f"turn {tid}: unsanitized discharge type")
    Episode._validate_available_data_time(value["available_data"], hours)
    return tid, hours


def validate_context(data: Any) -> dict[str, Any]:
    """Validate one frozen request context without loading evaluator artifacts.

    Historical observations must be ordered by both ID and admission-relative
    cutoff. Completeness and label provenance are guaranteed by the trusted
    builder, not provable from a standalone test-facing file.
    """
    _exact_fields(
        data,
        {"context_version", "turn_id", "patient_context", "history", "current_turn"},
        "MCQ context",
    )
    if data["context_version"] != CONTEXT_VERSION:
        raise ValueError("unsupported MCQ context version")
    current_id, current_hours = _validate_turn(data["current_turn"])
    if turn_id(data["turn_id"]) != current_id:
        raise ValueError("context turn_id differs from current_turn")
    patient = data["patient_context"]
    if not isinstance(patient, dict) or set(patient) - set(_CONTEXT_FIELDS):
        raise ValueError("patient_context contains unsupported fields")
    for group, values in patient.items():
        if not isinstance(values, dict) or set(values) - _CONTEXT_FIELDS[group]:
            raise ValueError(f"patient_context.{group} contains unsupported fields")
    history = data["history"]
    if not isinstance(history, list):
        raise TypeError("history must be a list")
    previous_id = 0
    previous_hours = -1.0
    for entry in history:
        _exact_fields(entry, {"turn", "ground_truth_actions"}, "history entry")
        tid, hours = _validate_turn(entry["turn"])
        if not previous_id < tid < current_id:
            raise ValueError(
                "history must have unique increasing IDs before current turn"
            )
        if not previous_hours <= hours <= current_hours:
            raise ValueError(
                "history cutoffs must increase and not exceed current cutoff"
            )
        actions = entry["ground_truth_actions"]
        if not isinstance(actions, list) or any(
            not isinstance(action, str) or not action.strip() for action in actions
        ):
            raise ValueError("historical GT must be a list of nonempty strings")
        previous_id, previous_hours = tid, hours
    return data


def build_context(episode: Episode, current_turn_id: int) -> dict[str, Any]:
    """Build context locally from all earlier turns, including untested turns.

    Never call this builder inside the test process: export its validated output
    first, then supply only that frozen context to the tested model. Uses copies
    so callers cannot mutate the source episode through the returned artifact.
    """
    current_turn_id = turn_id(current_turn_id)
    current_view = episode.agent_view(current_turn_id, current_turn=current_turn_id)
    # Enumerate only IDs here: do not sanitize or read GT from future turns.
    ids = [turn_id(tid) for tid in episode._gt_by_id]
    if len(ids) != len(episode._benchmark["turns"]):
        raise ValueError("episode contains duplicate turn IDs")
    history = [
        {
            "turn": episode.agent_turn(tid, current_turn=current_turn_id),
            "ground_truth_actions": episode.ground_truth(tid),
        }
        for tid in sorted(ids)
        if tid < current_turn_id
    ]
    data = copy.deepcopy(
        {
            "context_version": CONTEXT_VERSION,
            "turn_id": current_turn_id,
            "patient_context": current_view["patient_context"],
            "history": history,
            "current_turn": current_view["turn"],
        }
    )
    return validate_context(data)


def validate_context_set(
    data: Any, questions: dict[str, Any], patient_id: str
) -> dict[str, Any]:
    """Bind a strict context set to all frozen questions and one patient."""
    validate_questions(questions)
    _exact_fields(
        data, {"schema", "patient_id", "questions_sha256", "items"}, "context set"
    )
    if data["schema"] != "mcq-history-context-set-v1":
        raise ValueError("unsupported context set schema")
    if data["patient_id"] != str(patient_id):
        raise ValueError("context patient_id mismatch")
    if data["questions_sha256"] != fingerprint(questions):
        raise ValueError("context fingerprint differs from frozen questions")
    if not isinstance(data["items"], list):
        raise TypeError("context items must be a list")
    ids = [validate_context(item)["turn_id"] for item in data["items"]]
    if ids != [item["turn_id"] for item in questions["items"]]:
        raise ValueError("context IDs/order differ from frozen questions")
    return data


def load_context(path: Path) -> dict[str, Any]:
    """Load a single test-facing context using strict structural validation."""
    return validate_context(json.loads(path.read_text(encoding="utf-8")))
