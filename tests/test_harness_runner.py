"""Offline tests for retry accounting and checkpoint recovery."""

import importlib.util
import json
from pathlib import Path

import pytest

from medharnessbench.episode import Episode

RUNNER_PATH = Path(__file__).parents[1] / "run_agent.py"
RUNNER_SPEC = importlib.util.spec_from_file_location("local_run_agent", RUNNER_PATH)
assert RUNNER_SPEC is not None and RUNNER_SPEC.loader is not None
run_agent = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(run_agent)


def _episode(path: Path, turns: int = 1) -> Episode:
    return Episode(
        {
            "patient_id": "synthetic",
            "turns": [
                {
                    "turn_id": turn_id,
                    "timestamp": f"2026-01-0{turn_id} 00:00:00",
                    "time_since_admit_hours": turn_id - 1,
                    "turn_type": "initial",
                    "decision_point": f"Synthetic turn {turn_id}",
                    "available_data": {"observation": turn_id},
                    "ground_truth_actions": [],
                }
                for turn_id in range(1, turns + 1)
            ],
        }
    )


def test_failed_harness_attempt_is_retried_and_recorded(tmp_path, monkeypatch):
    replies = iter(
        [
            {
                "status": "error",
                "returncode": 1,
                "timed_out": False,
                "elapsed_seconds": 0.1,
                "tool_call_count": None,
                "error_category": "nonzero_exit",
                "answer": "",
            },
            {
                "status": "success",
                "returncode": 0,
                "timed_out": False,
                "elapsed_seconds": 0.2,
                "tool_call_count": None,
                "error_category": None,
                "answer": json.dumps(
                    {
                        "rationale": "No new action is warranted.",
                        "actions": [
                            {
                                "action": "Continue current management",
                                "status": "continue",
                                "evidence": "No finding warrants a new action.",
                            }
                        ],
                    }
                ),
            },
        ]
    )
    calls = []
    monkeypatch.setattr(run_agent, "invoke_harness", lambda *args, **kwargs: calls.append(1) or next(replies))
    episode = _episode(tmp_path / "synthetic.json")
    checkpoint = tmp_path / "partial.json"
    trajectory = run_agent.run_episode(
        tmp_path / "synthetic.json", None, "gpt-6-luna", 0, 4096, None, None,
        episode=episode, harness="pi", retries=1, checkpoint_path=checkpoint,
    )
    assert len(calls) == 2
    assert [a["status"] for a in trajectory["turns"][0]["attempts"]] == ["error", "success"]
    assert trajectory["turns"][0]["rationale"] == "No new action is warranted."
    assert trajectory["turns"][0]["action_parse_status"] == "valid"
    assert trajectory["turns"][0]["agent_actions"] == ["Continue current management"]
    assert trajectory["response_protocol"] == run_agent.RESPONSE_PROTOCOL
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["turns"][0]["attempts"][0]["attempt"] == 1


def test_interrupted_started_attempt_is_counted_before_retry(tmp_path, monkeypatch):
    episode = _episode(tmp_path / "synthetic.json")
    checkpoint = tmp_path / "partial.json"
    checkpoint.write_text(
        json.dumps(
            {
                "checkpoint_status": "in_progress",
                "source_file": str(tmp_path / "synthetic.json"),
                "patient_id": "synthetic",
                "harness": "pi",
                "model": "gpt-6-luna",
                "response_protocol": run_agent.RESPONSE_PROTOCOL,
                "turns": [],
                "pending_turn_id": 1,
                "pending_attempts": [{"attempt": 1, "status": "started"}],
            }
        ),
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(
        run_agent,
        "invoke_harness",
        lambda *args, **kwargs: calls.append(1)
        or {"status": "success", "returncode": 0, "timed_out": False, "elapsed_seconds": 0.2, "tool_call_count": 0, "error_category": None, "answer": "Done"},
    )
    trajectory = run_agent.run_episode(
        tmp_path / "synthetic.json", None, "gpt-6-luna", 0, 4096, None, None,
        episode=episode, harness="pi", retries=1, checkpoint_path=checkpoint,
    )
    assert len(calls) == 1
    assert [(a["attempt"], a["status"]) for a in trajectory["turns"][0]["attempts"]] == [
        (1, "interrupted_unknown"), (2, "success")
    ]
    assert trajectory["turns"][0]["action_parse_status"] == "invalid"


def test_structured_action_response_is_validated_and_preserves_duplicates():
    action = {
        "action": "Check current glucose",
        "status": "recommend_now",
        "evidence": "Only historical glucose is available.",
    }
    response = {
        "rationale": "The available result is historical.",
        "actions": [action, action],
    }
    encoded = "```json\n" + json.dumps(response) + "\n```"
    assert run_agent.parse_structured_response(encoded) == response
    assert run_agent.extract_action_lines(encoded) == [
        "Check current glucose",
        "Check current glucose",
    ]


def test_complete_trajectory_requires_the_current_response_protocol(tmp_path):
    episode = _episode(tmp_path / "synthetic.json")
    trajectory = tmp_path / "synthetic.trajectory.json"
    trajectory.write_text(json.dumps({"turns": [{"turn_id": 1}]}), encoding="utf-8")
    assert not run_agent.is_complete_trajectory(trajectory, episode)
    trajectory.write_text(
        json.dumps(
            {
                "response_protocol": run_agent.RESPONSE_PROTOCOL,
                "turns": [{"turn_id": 1}],
            }
        ),
        encoding="utf-8",
    )
    assert run_agent.is_complete_trajectory(trajectory, episode)


def test_structured_response_requires_evidence_and_exact_continue_action():
    response = {
        "rationale": "No new action is warranted.",
        "actions": [
            {
                "action": "Check CBC",
                "status": "continue",
                "evidence": "Synthetic evidence.",
            }
        ],
    }
    with pytest.raises(ValueError, match="invalid_continue_action"):
        run_agent.parse_structured_response(json.dumps(response))


@pytest.mark.parametrize(
    ("response", "error"),
    [
        ("Actions:\n- Check CBC", "invalid_json"),
        (
            json.dumps({"rationale": "x", "actions": [], "extra": True}),
            "invalid_top_level_schema",
        ),
        (
            json.dumps(
                {
                    "rationale": "x",
                    "actions": [{"action": "A", "status": "new", "evidence": "E"}],
                }
            ),
            "invalid_action_status",
        ),
    ],
)
def test_malformed_or_legacy_action_output_is_rejected(response, error):
    with pytest.raises(ValueError, match=error):
        run_agent.parse_structured_response(response)
