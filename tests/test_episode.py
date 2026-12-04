"""Unit tests for medharnessbench.episode (ground-truth isolation)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from medharnessbench.episode import AGENT_VIEW_VERSION, Episode

BENCHMARK = {
    "patient_id": "10006580",
    "admit_time": "2137-08-10 11:00:00",
    "demographics": {"age": 63, "sex": "F"},
    "admission": {
        "admission_type": "ELECTIVE",
        "admission_location": "PHYSICIAN REFERRAL",
        "insurance": "Medicaid",
    },
    "primary_diagnosis": {"code": "25000", "description": "Diabetes"},
    "diagnoses": [{"seq": 1, "code": "25000", "description": "Diabetes"}],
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
            "turn_type": "discharge_planning",
            "decision_point": (
                "Potassium 6.8 mEq/L. Discharge expected in ~24 h; plan ahead."
            ),
            "available_data": {"labs": {"Potassium": {"value": 6.8}}},
            "ground_truth_actions": ["Transferred to CVICU"],
        },
    ],
}


@pytest.fixture()
def benchmark_file(tmp_path: Path) -> Path:
    path = tmp_path / "patient_10006580.json"
    path.write_text(json.dumps(BENCHMARK))
    return path


class TestAgentView:
    def test_agent_turns_never_contain_ground_truth(self, benchmark_file: Path) -> None:
        episode = Episode.from_file(benchmark_file)
        serialized = json.dumps(episode.agent_turns)
        assert "ground_truth" not in serialized

    def test_patient_context_is_allowlisted_and_versioned(
        self, benchmark_file: Path
    ) -> None:
        episode = Episode.from_file(benchmark_file)
        context = episode.patient_context
        assert episode.agent_context == context
        assert context == {
            "demographics": {"age": 63, "sex": "F"},
            "admission": {
                "admission_type": "ELECTIVE",
                "admission_location": "PHYSICIAN REFERRAL",
            },
        }
        assert "patient_id" not in context
        assert "primary_diagnosis" not in context
        assert "diagnoses" not in context
        assert "admit_time" not in context
        assert "discharge_time" not in context
        assert "ground_truth" not in json.dumps(context)

    def test_agent_view_contains_only_one_versioned_sanitized_turn(
        self, benchmark_file: Path
    ) -> None:
        view = Episode.from_file(benchmark_file).agent_view(2)
        serialized = json.dumps(view)
        assert view["agent_view_version"] == AGENT_VIEW_VERSION
        assert view["turn"]["turn_id"] == 2
        assert view["turn"]["turn_type"] is None
        assert view["turn"]["decision_point"] == "Potassium 6.8 mEq/L."
        assert "Discharge expected" not in serialized
        assert "ground_truth_actions" not in serialized
        assert "turns" not in view

    def test_actual_discharge_label_is_hidden(self) -> None:
        benchmark = copy.deepcopy(BENCHMARK)
        benchmark["turns"][1]["turn_type"] = "discharge"
        assert Episode(benchmark).agent_turn(2)["turn_type"] is None

    def test_agent_turn_keeps_prompt_relevant_keys(self, benchmark_file: Path) -> None:
        turn = Episode.from_file(benchmark_file).agent_turn(2)
        assert set(turn) == {
            "turn_id",
            "timestamp",
            "time_since_admit_hours",
            "turn_type",
            "decision_point",
            "available_data",
        }
        assert turn["turn_type"] is None
        assert turn["decision_point"] == "Potassium 6.8 mEq/L."
        assert turn["available_data"] == {"labs": {"Potassium": {"value": 6.8}}}

    def test_agent_turns_carry_no_future_content(self, benchmark_file: Path) -> None:
        # Turn 1's agent view must not reveal turn 2's decision point.
        first = json.dumps(Episode.from_file(benchmark_file).agent_turn(1))
        assert "Potassium 6.8" not in first

    def test_future_available_data_timestamp_is_rejected(self) -> None:
        benchmark = copy.deepcopy(BENCHMARK)
        benchmark["turns"][0]["available_data"] = {
            "labs": {"Potassium": {"hours_from_admit": 1.0}}
        }
        with pytest.raises(ValueError, match="future available_data timestamp"):
            Episode(benchmark).agent_turn(1)

    def test_unknown_turn_id_raises(self, benchmark_file: Path) -> None:
        episode = Episode.from_file(benchmark_file)
        with pytest.raises(KeyError, match="turn_id"):
            episode.agent_turn(99)


class TestGroundTruth:
    def test_ground_truth_scoring_side_only(self, benchmark_file: Path) -> None:
        episode = Episode.from_file(benchmark_file)
        assert episode.ground_truth(1) == ["Continue current management"]
        assert episode.ground_truth(2) == ["Transferred to CVICU"]

    def test_unknown_turn_id_raises(self, benchmark_file: Path) -> None:
        with pytest.raises(KeyError):
            Episode.from_file(benchmark_file).ground_truth(99)


class TestConstruction:
    def test_missing_keys_rejected(self) -> None:
        with pytest.raises(ValueError, match="missing"):
            Episode({"patient_id": "1"})

    def test_patient_id_exposed(self, benchmark_file: Path) -> None:
        assert Episode.from_file(benchmark_file).patient_id == "10006580"
