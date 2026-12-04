"""Unit tests for medharnessbench.multiturn_scorer (judge mocked out)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from medharnessbench import multiturn_scorer as mts

BENCHMARK = {
    "patient_id": "10006580",
    "admit_time": "2137-08-10 11:00:00",
    "discharge_time": "2137-08-15 13:25:00",
    "demographics": {"age": 63, "sex": "F"},
    "admission": {"admission_type": "ELECTIVE"},
    "primary_diagnosis": {"seq": 1, "code": "25000", "description": "Diabetes"},
    "diagnoses": [],
    "turns": [
        {
            "turn_id": 1,
            "timestamp": "2137-08-10 11:00:00",
            "time_since_admit_hours": 0.0,
            "turn_type": "initial",
            "decision_point": "Initial assessment.",
            "available_data": {"labs": {}, "medications": []},
            "ground_truth_actions": ["Continue current management"],
        },
        {
            "turn_id": 2,
            "timestamp": "2137-08-11 11:00:00",
            "time_since_admit_hours": 24.0,
            "turn_type": "routine",
            "decision_point": "Glucose trending up.",
            "available_data": {"labs": {}, "medications": []},
            "ground_truth_actions": ["Started Insulin 0 UNIT, SC"],
        },
        {
            "turn_id": 3,
            "timestamp": "2137-08-12 11:00:00",
            "time_since_admit_hours": 48.0,
            "turn_type": "critical",
            "decision_point": "Potassium 6.8 mEq/L, peaked T waves.",
            "available_data": {"labs": {"Potassium": {"value": 6.8}}},
            "ground_truth_actions": [
                "Transferred to Cardiac Vascular Intensive Care Unit (CVICU)"
            ],
        },
        {
            "turn_id": 4,
            "timestamp": "2137-08-15 11:00:00",
            "time_since_admit_hours": 120.0,
            "turn_type": "discharge",
            "decision_point": "Discharge countdown.",
            "available_data": {"labs": {}, "medications": []},
            "ground_truth_actions": ["Discharged to HOME"],
        },
    ],
}

TRAJECTORY = {
    "patient_id": "10006580",
    "turns": [
        {"turn_id": 1, "agent_actions": ["Continue current management"]},
        {"turn_id": 2, "agent_actions": ["Started Insulin 0 UNIT, SC"]},
        {
            "turn_id": 3,
            "agent_actions": [
                "Transferred to Cardiac Vascular Intensive Care Unit (CVICU)"
            ],
            "rationale": "Hyperkalemia needs monitoring.",
        },
        {"turn_id": 4, "agent_actions": ["Discharged to HOME"]},
    ],
}


def _mock_client(verdicts: list) -> MagicMock:
    """Build a fake Anthropic client returning the given verdicts in order.

    Entries are verdict strings ("pass"/"fail"/"n/a") or full verdict
    dicts (must include "verdict", may carry a coverage "score").
    """
    cycle = iter(verdicts)

    def create(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        if "Required JSON schema:" in prompt:
            payload = {
                "action_type": "other",
                "drug_name": None,
                "dose": None,
                "unit": None,
                "route": None,
                "lab_name": None,
                "rationale": None,
            }
        elif "semantic equivalence" in prompt:
            payload = {"equivalent": True, "reason": "Equivalent in the test fixture."}
        else:
            item = next(cycle)
            payload = (
                item
                if isinstance(item, dict)
                else {"verdict": item, "reason": "test reason", "actions": []}
            )
        block = MagicMock()
        block.type = "text"
        block.text = json.dumps(payload)
        response = MagicMock()
        response.content = [block]
        return response

    client = MagicMock()
    client.messages.create = MagicMock(side_effect=create)
    return client


def _score(verdicts: list[str]) -> dict:
    return mts.score_trajectory(
        BENCHMARK,
        TRAJECTORY,
        model="mock",
        client=_mock_client(verdicts),
    )


class TestScoreTrajectory:
    def test_all_pass_gives_full_rewards(self) -> None:
        card = _score(["pass"] * 9)
        assert card["binary_reward"] == 1.0
        assert card["mean_fractional"] == 1.0
        assert card["critical_fractional"] == 1.0
        assert card["num_turns"] == 4
        assert card["failed_actions"] == []
        for ts in card["turn_scores"]:
            assert ts["binary_reward"] == 1.0
            assert ts["fractional_reward"] == 1.0

    def test_check_order_and_na_marking(self) -> None:
        card = _score(["pass"] * 9)
        checks = card["turn_scores"][0]["checks"]
        assert [(c["name"], c["verdict"]) for c in checks] == [
            ("action_coverage", "n/a"),
            ("no_hallucinated_actions", "pass"),
            ("continue_correctness", "pass"),
            ("critical_response", "n/a"),
        ]
        assert card["turn_scores"][2]["total_applicable_checks"] == 3

    def test_continue_turn_new_order_fails(self) -> None:
        # Turn 1's continue_correctness check fails (agent started a new order).
        card = _score(
            ["pass", "fail", "pass", "pass", "pass", "pass", "pass", "pass", "pass"]
        )
        assert card["turn_scores"][0]["binary_reward"] == 1.0
        assert card["turn_scores"][0]["fractional_reward"] == 1.0
        assert card["turn_scores"][0]["checks"][2]["verdict"] == "fail"
        assert card["binary_reward"] == 1.0
        assert any(
            failed["check"] == "continue_correctness"
            for failed in card["failed_actions"]
        )

    def test_critical_check_participates(self) -> None:
        # Turn 3's critical_response check fails.
        card = _score(
            ["pass", "pass", "pass", "pass", "pass", "pass", "fail", "pass", "pass"]
        )
        assert card["turn_scores"][2]["fractional_reward"] == 1.0
        assert card["turn_scores"][2]["checks"][3]["verdict"] == "fail"
        assert card["critical_fractional"] == 1.0

    def test_na_excluded_from_fractional(self) -> None:
        # Turn 3: coverage fail, hallucination n/a, critical pass -> 1/2.
        card = _score(
            ["pass", "pass", "pass", "pass", "fail", "n/a", "pass", "pass", "pass"]
        )
        assert card["turn_scores"][2]["fractional_reward"] == 1.0
        assert card["turn_scores"][2]["total_applicable_checks"] == 2
        assert card["turn_scores"][2]["checks"][0]["verdict"] == "fail"

    def test_mean_and_progress_aggregates(self) -> None:
        # Hybrid action scores stay perfect for identical action text; the
        # legacy check verdicts remain separately available for diagnostics.
        card = _score(
            ["fail", "pass", "fail", "fail", "fail", "pass", "n/a", "pass", "pass"]
        )
        assert card["mean_fractional"] == 1.0
        assert card["first_vs_last_half"]["first_half"] == 1.0
        assert card["first_vs_last_half"]["last_half"] == 1.0
        assert card["first_vs_last_half"]["delta"] == 0.0

    def test_deterministic_block_embedded(self) -> None:
        card = _score(["pass"] * 9)
        det = card["turn_scores"][2]["deterministic"]
        assert det["deterministic_reward"] == 1.0
        assert det["missed_actions"] == []
        assert card["deterministic_reward"] == 1.0

    def test_partial_coverage_score_feeds_fractional(self) -> None:
        # Legacy coverage retains its partial diagnostic score; the new
        # hybrid score is based on normalized action and semantic matching.
        card = _score(
            [
                "pass",
                "pass",
                {
                    "verdict": "fail",
                    "reason": "r",
                    "actions": ["Started Insulin 0 UNIT, SC"],
                    "coverage": [
                        {
                            "action": "Started Insulin 0 UNIT, SC",
                            "level": "partial",
                        }
                    ],
                },
                "pass",
                "pass",
                "pass",
                "pass",
                "pass",
                "pass",
            ]
        )
        t2 = card["turn_scores"][1]
        assert t2["checks"][0]["name"] == "action_coverage"
        assert t2["checks"][0]["score"] == pytest.approx(0.5)
        assert t2["fractional_reward"] == 1.0
        assert t2["binary_reward"] == 1.0
        assert card["binary_reward"] == 1.0

    def test_failed_actions_carry_judge_actions(self) -> None:
        # Call 3 is turn 2's action_coverage check; a fail must surface its
        # judge-reported actions in failed_actions.
        verdicts = ["pass"] * 2 + ["fail"] + ["pass"] * 6
        cycle = iter(verdicts)

        def create(**kwargs):
            prompt = kwargs["messages"][0]["content"]
            if "Required JSON schema:" in prompt:
                payload = {
                    "action_type": "other",
                    "drug_name": None,
                    "dose": None,
                    "unit": None,
                    "route": None,
                    "lab_name": None,
                    "rationale": None,
                }
            elif "semantic equivalence" in prompt:
                payload = {"equivalent": True, "reason": "Equivalent in the test fixture."}
            else:
                verdict = next(cycle)
                payload = {"verdict": verdict, "reason": "r"}
                if verdict == "fail":
                    payload["actions"] = ["Started Insulin 0 UNIT, SC"]
            block = MagicMock()
            block.type = "text"
            block.text = json.dumps(payload)
            response = MagicMock()
            response.content = [block]
            return response

        client = MagicMock()
        client.messages.create = MagicMock(side_effect=create)
        card = mts.score_trajectory(BENCHMARK, TRAJECTORY, model="mock", client=client)
        failed = [f for f in card["failed_actions"] if f["check"] == "action_coverage"]
        assert failed and failed[0]["actions"] == ["Started Insulin 0 UNIT, SC"]


class TestTrajectoryValidation:
    def test_missing_turn_raises(self) -> None:
        bad = {**TRAJECTORY, "turns": TRAJECTORY["turns"][:3]}
        with pytest.raises(ValueError, match="missing turns"):
            mts.score_trajectory(
                BENCHMARK, bad, model="mock", client=_mock_client(["pass"])
            )

    def test_patient_id_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="patient_id mismatch"):
            mts.score_trajectory(
                BENCHMARK,
                {**TRAJECTORY, "patient_id": "999"},
                model="mock",
                client=_mock_client(["pass"]),
            )

    def test_malformed_turns_raise(self) -> None:
        with pytest.raises(TypeError, match="turns"):
            mts.score_trajectory(
                BENCHMARK,
                {"patient_id": "10006580", "turns": "nope"},
                model="mock",
                client=_mock_client(["pass"]),
            )


class TestLoaders:
    def test_load_benchmark_missing_keys(self, tmp_path) -> None:
        path = tmp_path / "p.json"
        path.write_text(json.dumps({"patient_id": "1"}))
        with pytest.raises(ValueError, match="missing"):
            mts.load_benchmark(path)

    def test_load_trajectory_rejects_non_list_turns(self, tmp_path) -> None:
        path = tmp_path / "t.json"
        path.write_text(json.dumps({"patient_id": "1", "turns": {}}))
        with pytest.raises(TypeError, match="turns"):
            mts.load_trajectory(path)
