"""Versioned, cutoff-safe agent views over benchmark episodes.

The raw benchmark is retrospective. Agent-facing views therefore use an
explicit context allowlist, omit un-timestamped diagnosis/discharge metadata,
strip cues derived from the actual discharge time, and expose one turn at a
time. Ground truth remains available only through :meth:`ground_truth` for
scoring and is never part of an agent view.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from medharnessbench.multiturn_scorer import load_benchmark

AGENT_VIEW_VERSION = "cutoff-safe-v1"

_AGENT_CONTEXT_FIELDS = {
    "demographics": ("age", "sex"),
    "admission": ("admission_type", "admission_location"),
}
_DISCHARGE_CUE = re.compile(
    r"\s*Discharge expected in ~\d+(?:\.\d+)? h; plan ahead\.?",
    flags=re.IGNORECASE,
)
_AGENT_TURN_KEYS = (
    "turn_id",
    "timestamp",
    "time_since_admit_hours",
    "turn_type",
    "decision_point",
    "available_data",
)


class Episode:
    """One benchmark patient split into agent-facing turns and hidden GT.

    Attributes:
        patient_id: MIMIC-IV subject id of the benchmark patient.
    """

    def __init__(self, benchmark: dict[str, Any]) -> None:
        """Wrap a parsed benchmark dict.

        Args:
            benchmark: Parsed ``benchmark/patient_<id>.json`` dict.

        Raises:
            ValueError: If ``patient_id`` or ``turns`` is missing.
        """
        if "patient_id" not in benchmark or "turns" not in benchmark:
            raise ValueError("benchmark missing 'patient_id' or 'turns'")
        self.patient_id: Any = benchmark["patient_id"]
        self._benchmark = benchmark
        self._gt_by_id = {
            turn["turn_id"]: turn.get("ground_truth_actions") or []
            for turn in benchmark["turns"]
        }

    @classmethod
    def from_file(cls, path: str | Path) -> Episode:
        """Load an episode from a ``benchmark/patient_<id>.json`` file."""
        return cls(load_benchmark(path))

    @property
    def agent_context(self) -> dict[str, Any]:
        """Return cutoff-safe, allowlisted context without identifiers/outcomes."""
        safe: dict[str, Any] = {}
        for group, fields in _AGENT_CONTEXT_FIELDS.items():
            source = self._benchmark.get(group)
            if isinstance(source, dict):
                selected = {key: source[key] for key in fields if key in source}
                if selected:
                    safe[group] = selected
        return safe

    @property
    def patient_context(self) -> dict[str, Any]:
        """Compatibility alias for :attr:`agent_context`.

        This property intentionally no longer exposes the raw benchmark's
        un-timestamped diagnoses, patient identifier, or discharge time.
        """
        return self.agent_context

    def _safe_agent_turn(self, source: dict[str, Any]) -> dict[str, Any]:
        turn = {key: source.get(key) for key in _AGENT_TURN_KEYS}
        cutoff = turn.get("time_since_admit_hours")
        self._validate_available_data_time(turn.get("available_data"), cutoff)

        if turn.get("turn_type") in {"discharge_planning", "discharge"}:
            # These labels encode actual discharge timing, not a documented
            # decision-time estimate. Do not expose the retrospective cue.
            turn["turn_type"] = None
        decision_point = turn.get("decision_point")
        if isinstance(decision_point, str):
            decision_point = _DISCHARGE_CUE.sub("", decision_point).strip()
            turn["decision_point"] = decision_point
        return turn

    @staticmethod
    def _validate_available_data_time(available_data: Any, cutoff: Any) -> None:
        """Reject timestamped observations later than the current turn."""
        if not isinstance(cutoff, (int, float)):
            return

        def walk(value: Any, path: str = "available_data") -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    child_path = f"{path}.{key}"
                    if (
                        key in {"hours_from_admit", "started_hours_from_admit"}
                        and isinstance(child, (int, float))
                        and not isinstance(child, bool)
                        and child > cutoff
                    ):
                        raise ValueError(
                            f"future available_data timestamp at {child_path}: "
                            f"{child} > turn cutoff {cutoff}"
                        )
                    walk(child, child_path)
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    walk(child, f"{path}[{index}]")

        walk(available_data)

    @property
    def agent_turns(self) -> list[dict[str, Any]]:
        """Return sanitized turns; callers should pass only the current one."""
        return [self._safe_agent_turn(turn) for turn in self._benchmark["turns"]]

    def agent_turn(
        self, turn_id: Any, *, current_turn: Any | None = None
    ) -> dict[str, Any]:
        """Return one sanitized, time-bounded agent turn.

        Args:
            turn_id: Requested turn identifier.
            current_turn: Trusted runner-controlled clock. If supplied, requests
                for turns after this value are rejected.

        Raises:
            KeyError: If the turn_id is unknown.
            ValueError: If the request is for a future turn or timestamped
                available data exceeds the turn cutoff.
        """
        if current_turn is not None and turn_id > current_turn:
            raise ValueError(
                "Error: Access to future events is restricted. "
                f"You are currently at turn {current_turn}."
            )
        for source in self._benchmark["turns"]:
            if source.get("turn_id") == turn_id:
                return self._safe_agent_turn(source)
        raise KeyError(f"Unknown turn_id: {turn_id}")

    def agent_view(
        self, turn_id: Any, *, current_turn: Any | None = None
    ) -> dict[str, Any]:
        """Return a versioned safe context plus exactly one current turn."""
        return {
            "agent_view_version": AGENT_VIEW_VERSION,
            "patient_context": self.agent_context,
            "turn": self.agent_turn(turn_id, current_turn=current_turn),
        }

    def ground_truth(self, turn_id: Any) -> list[str]:
        """Return the ground-truth actions for one turn (scoring only).

        Raises:
            KeyError: If the turn_id is unknown.
        """
        return list(self._gt_by_id[turn_id])
