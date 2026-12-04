"""Unit tests for medharnessbench.scorer (LLM judge mocked out)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from medharnessbench import scorer

CHECKS = [
    {"name": "check_alpha", "description": "desc a", "rubric": "rubric a"},
    {"name": "check_beta", "description": "desc b", "rubric": "rubric b"},
    {"name": "check_gamma", "description": "desc c", "rubric": "rubric c"},
]


@pytest.fixture()
def task_dir(tmp_path: Path) -> Path:
    """A minimal synthetic task directory (task.json + expectations.json)."""
    d = tmp_path / "task_demo"
    d.mkdir()
    (d / "task.json").write_text(
        json.dumps(
            {
                "task_id": "task_demo",
                "subject_id": "10006580",
                "instruction": "Review the admission.",
                "max_answer_chars": 5000,
            }
        )
    )
    (d / "expectations.json").write_text(
        json.dumps({"task_id": "task_demo", "checks": CHECKS})
    )
    return d


def _mock_client(verdicts: list[str]) -> MagicMock:
    """Build a fake Anthropic client returning the given verdicts in order."""
    cycle = iter(verdicts)

    def create(**kwargs):
        block = MagicMock()
        block.type = "text"
        block.text = json.dumps({"verdict": next(cycle), "reason": "test reason"})
        response = MagicMock()
        response.content = [block]
        return response

    client = MagicMock()
    client.messages.create = MagicMock(side_effect=create)
    return client


class TestLoadTask:
    def test_loads_synthetic_task(self, task_dir: Path) -> None:
        spec = scorer.load_task(task_dir)
        assert spec.task_id == "task_demo"
        assert spec.subject_id == "10006580"
        assert len(spec.checks) == 3
        for check in spec.checks:
            assert {"name", "description", "rubric"} <= check.keys()

    def test_task_id_mismatch_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "badtask"
        bad.mkdir()
        (bad / "task.json").write_text(
            json.dumps({"task_id": "badtask", "subject_id": "x", "instruction": "y"})
        )
        (bad / "expectations.json").write_text(
            json.dumps({"task_id": "OTHER", "checks": []})
        )
        with pytest.raises(ValueError, match="task_id mismatch"):
            scorer.load_task(bad)

    def test_dir_name_mismatch_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "dirA"
        bad.mkdir()
        payload = {"task_id": "dirB", "subject_id": "x", "instruction": "y"}
        (bad / "task.json").write_text(json.dumps(payload))
        (bad / "expectations.json").write_text(
            json.dumps({"task_id": "dirB", "checks": []})
        )
        with pytest.raises(ValueError, match="does not match directory"):
            scorer.load_task(bad)

    def test_check_missing_field_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "t"
        bad.mkdir()
        (bad / "task.json").write_text(
            json.dumps({"task_id": "t", "subject_id": "x", "instruction": "y"})
        )
        (bad / "expectations.json").write_text(
            json.dumps({"task_id": "t", "checks": [{"name": "c"}]})
        )
        with pytest.raises(ValueError, match="missing"):
            scorer.load_task(bad)


class TestParseVerdict:
    def test_parses_json_from_surrounding_text(self) -> None:
        verdict = scorer._parse_verdict(
            'Some preamble {"verdict": "pass", "reason": "ok"} trailing'
        )
        assert verdict["verdict"] == "pass"

    def test_rejects_missing_json(self) -> None:
        with pytest.raises(ValueError, match="no JSON object"):
            scorer._parse_verdict("no json here")

    def test_rejects_invalid_verdict_value(self) -> None:
        with pytest.raises(ValueError, match="invalid verdict"):
            scorer._parse_verdict('{"verdict": "maybe", "reason": "x"}')


class TestScoreAnswer:
    def test_all_pass_gives_binary_one(self, task_dir: Path) -> None:
        card = scorer.score_answer(
            task_dir,
            "answer text",
            model="mock",
            client=_mock_client(["pass"] * 3),
        )
        assert card["binary_reward"] == 1.0
        assert card["fractional_reward"] == 1.0
        assert card["passed_checks"] == 3
        assert card["failed_checks"] == []
        assert len(card["checks"]) == 3

    def test_partial_credit_and_failed_list(self, task_dir: Path) -> None:
        card = scorer.score_answer(
            task_dir,
            "answer text",
            model="mock",
            client=_mock_client(["pass", "fail", "n/a"]),
        )
        assert card["binary_reward"] == 0.0
        # n/a excluded from the denominator: 1/2 applicable passed.
        assert card["fractional_reward"] == pytest.approx(0.5)
        assert card["failed_checks"] == ["check_beta"]

    def test_all_na_gives_zero_rewards(self, task_dir: Path) -> None:
        card = scorer.score_answer(
            task_dir,
            "answer text",
            model="mock",
            client=_mock_client(["n/a"] * 3),
        )
        assert card["binary_reward"] == 0.0
        assert card["fractional_reward"] == 0.0

    def test_answer_truncated_to_max_chars(self, task_dir: Path) -> None:
        spec = scorer.load_task(task_dir)
        assert spec.max_answer_chars is not None
        client = _mock_client(["pass"] * 3)
        scorer.score_answer(task_dir, "x" * 99999, model="mock", client=client)
        sent_prompt = client.messages.create.call_args_list[0].kwargs["messages"][0][
            "content"
        ]
        assert "x" * (spec.max_answer_chars + 1) not in sent_prompt

    def test_scorecard_metadata(self, task_dir: Path) -> None:
        card = scorer.score_answer(
            task_dir, "a", model="mock-judge-1", client=_mock_client(["pass"] * 3)
        )
        assert card["task_id"] == "task_demo"
        assert card["judge_model"] == "mock-judge-1"
        assert card["total_checks"] == 3
