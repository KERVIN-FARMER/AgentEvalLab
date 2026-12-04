"""MCP server exposing benchmark episodes as agent-readable resources.

Run with::

    python -m medharnessbench.mcp_server

The server speaks streamable HTTP at ``/mcp``. Patient data is exposed
through MCP *resources*:

- ``medharness://patients`` -- JSON list of benchmark ``patient_id`` values.
- ``medharness://patient/<patient_id>`` -- versioned, allowlisted context
  (demographics and admission type/location only).
- ``medharness://patient/<patient_id>/turn/<turn_id>`` -- the versioned safe
  context plus exactly one sanitized turn.

One tool, ``get_patient_turn(patient_id, turn_id)``, returns that same
single-turn view. It is the practical access path for clients that cannot read
MCP resource templates -- notably pi's MCP adapter -- and keeps the tool count
at one instead of ~325.

Ground truth never reaches a resource: the turn and context views come from
:class:`medharnessbench.episode.Episode`, which structurally strips
``ground_truth_actions``. Read one turn at a time -- never replay a whole
episode -- so no turn's information can leak into another.

Configuration via environment variables:

- ``MEDHARNESS_BENCHMARK_DIR``: directory holding the ``patient_<id>.json``
  benchmark files. Defaults to ``./benchmark_fixed``.
- ``MEDHARNESS_HOST`` / ``MEDHARNESS_PORT``: bind address.
  Defaults to ``0.0.0.0:8030``.
"""

from __future__ import annotations

import json
import os
import signal
from functools import lru_cache
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from medharnessbench.episode import AGENT_VIEW_VERSION, Episode

DEFAULT_PORT = 8030
DEFAULT_BENCHMARK_DIR = "./benchmark_fixed"


def _benchmark_dir() -> Path:
    """Resolve the benchmark directory from the environment."""
    return Path(os.environ.get("MEDHARNESS_BENCHMARK_DIR", DEFAULT_BENCHMARK_DIR))


@lru_cache(maxsize=64)
def _episode(benchmark_dir: str, patient_id: str) -> Episode:
    """Load and cache one benchmark episode (ground truth stays hidden).

    Args:
        benchmark_dir: Directory holding ``patient_<id>.json`` files.
        patient_id: Benchmark patient identifier.

    Returns:
        The parsed :class:`Episode`.

    Raises:
        KeyError: If no ``patient_<id>.json`` exists for ``patient_id``.
    """
    path = Path(benchmark_dir) / f"patient_{patient_id}.json"
    if not path.is_file():
        raise KeyError(f"Unknown patient_id: {patient_id}")
    return Episode.from_file(path)


def _turn_key(turn_id: str) -> Any:
    """Coerce a URI ``turn_id`` segment into the episode's turn_id type."""
    try:
        return int(turn_id)
    except ValueError:
        return turn_id


def _safe_json(obj: Any) -> str:
    """Serialize a resource payload as pretty, non-ASCII-escaped JSON."""
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _current_state() -> tuple[str, int]:
    """Read the patient and turn clock controlled by the episode runner."""
    state_file = os.environ.get("MEDHARNESS_CURRENT_TURN_FILE")
    if not state_file:
        raise ValueError(
            "Temporal access guard is not configured; turn lookup is disabled."
        )
    try:
        state = json.loads(Path(state_file).read_text(encoding="utf-8"))
        patient_id = str(state["patient_id"])
        current_turn = int(state["current_turn"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Temporal access guard is unavailable; turn lookup is disabled."
        ) from exc
    if patient_id in {"", "None"} or current_turn < 1:
        raise ValueError(
            "Temporal access guard is not initialized; turn lookup is disabled."
        )
    return patient_id, current_turn


def _guard_turn_access(patient_id: str, requested_turn: Any) -> int:
    """Reject cross-patient and future-turn lookups against runner state."""
    current_patient, current_turn = _current_state()
    if str(patient_id) != current_patient:
        raise ValueError("Error: Access to another patient's events is restricted.")
    if requested_turn > current_turn:
        raise ValueError(
            "Error: Access to future events is restricted. "
            f"You are currently at turn {current_turn}."
        )
    return current_turn


def build_mcp(host: str | None = None, port: int | None = None) -> FastMCP:
    """Create the FastMCP server exposing benchmark episodes as resources.

    Args:
        host: Bind host; defaults to ``MEDHARNESS_HOST`` or ``0.0.0.0``.
        port: Bind port; defaults to ``MEDHARNESS_PORT`` or 8030.

    Returns:
        A configured ``FastMCP`` ready for ``run(transport=...)``.
    """
    mcp = FastMCP(
        "medharnessbench",
        host=host or os.environ.get("MEDHARNESS_HOST", "0.0.0.0"),
        port=port or int(os.environ.get("MEDHARNESS_PORT", str(DEFAULT_PORT))),
    )

    @mcp.resource("medharness://patients", mime_type="application/json")
    def list_patients() -> str:
        """List benchmark patient_ids available in this environment.

        Returns:
            JSON list of ``patient_id`` strings (sorted).
        """
        pids = sorted(
            p.name[len("patient_") : -len(".json")]
            for p in _benchmark_dir().glob("patient_*.json")
        )
        return _safe_json(pids)

    @mcp.resource(
        "medharness://patient/{patient_id}", mime_type="application/json"
    )
    def patient_context(patient_id: str) -> str:
        """Versioned allowlisted context for one patient (ground truth excluded).

        Args:
            patient_id: Benchmark patient identifier (see
                ``medharness://patients``).

        Returns:
            Versioned JSON containing only allowlisted demographics and
            admission type/location; no identifiers, diagnoses, dates, turns,
            or ground truth.

        Raises:
            KeyError: If ``patient_id`` is unknown.
        """
        current_patient, _ = _current_state()
        if str(patient_id) != current_patient:
            raise ValueError("Error: Access to another patient's events is restricted.")
        episode = _episode(str(_benchmark_dir()), patient_id)
        return _safe_json({
            "agent_view_version": AGENT_VIEW_VERSION,
            "patient_context": episode.agent_context,
        })

    @mcp.resource(
        "medharness://patient/{patient_id}/turn/{turn_id}",
        mime_type="application/json",
    )
    def patient_turn(patient_id: str, turn_id: str) -> str:
        """Versioned safe context and exactly one sanitized agent turn.

        Args:
            patient_id: Benchmark patient identifier.
            turn_id: Turn identifier within the episode.

        Returns:
            Versioned JSON containing allowlisted patient context and one
            turn's ``timestamp``, ``time_since_admit_hours``, ``turn_type``,
            ``decision_point`` and ``available_data``.

        Raises:
            KeyError: If ``patient_id`` or ``turn_id`` is unknown.
        """
        episode = _episode(str(_benchmark_dir()), patient_id)
        requested_turn = _turn_key(turn_id)
        current_turn = _guard_turn_access(patient_id, requested_turn)
        return _safe_json(
            episode.agent_view(requested_turn, current_turn=current_turn)
        )

    @mcp.tool(structured_output=False)
    def get_patient_turn(patient_id: str, turn_id: int) -> str:
        """Get one versioned safe view: allowlisted context plus one turn.

        Registered as a tool so clients that cannot read MCP resource
        templates can still fetch turns one at a time (pi's MCP adapter maps
        only static resources to tools).

        The result contains the safe context and only the requested turn; it
        never contains the episode's other turns or ground truth.

        Returns JSON *text* with ``structured_output=False`` on purpose:
        otherwise FastMCP attaches a ``structuredContent`` copy of the payload
        alongside the text content, and clients that render both (pi's adapter
        does) show the model the same turn twice.

        Args:
            patient_id: Benchmark patient identifier (see
                ``medharness://patients``).
            turn_id: Turn identifier within the episode.

        Returns:
            Versioned JSON text with allowlisted ``patient_context`` and one
            sanitized ``turn``. Ground truth is structurally stripped, so
            ``ground_truth_actions`` can never appear.

        Raises:
            KeyError: If ``patient_id`` or ``turn_id`` is unknown.
        """
        episode = _episode(str(_benchmark_dir()), patient_id)
        requested_turn = _turn_key(str(turn_id))
        current_turn = _guard_turn_access(patient_id, requested_turn)
        return _safe_json(
            episode.agent_view(requested_turn, current_turn=current_turn)
        )

    return mcp


def main() -> None:
    """Start the MCP server (streamable HTTP transport)."""
    mcp = build_mcp()

    def _force_exit(signum: int, frame: Any) -> None:
        # uvicorn's graceful shutdown waits for open SSE streams to close;
        # a client that vanished would leave this process hanging forever,
        # so exit hard on SIGTERM/SIGINT. The server is stateless, so
        # skipping cleanup is safe.
        os._exit(0)

    signal.signal(signal.SIGTERM, _force_exit)
    signal.signal(signal.SIGINT, _force_exit)

    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()