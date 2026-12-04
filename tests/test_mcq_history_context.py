"""Offline regression checks for explicit historical-GT MCQ administration."""

from __future__ import annotations

import copy
import json
from argparse import Namespace
from pathlib import Path

import pytest
from test_professional_mcq_workflow import WORKFLOW_MODULE as runner
from test_professional_mcq_workflow import synthetic_distractors

from medharnessbench.episode import Episode
from medharnessbench.mcq_context import (
    build_context,
    validate_context,
    validate_context_set,
)
from medharnessbench.mcq_protocol import fingerprint, load_questions, write_json


@pytest.fixture()
def episode() -> Episode:
    return Episode(
        {
            "patient_id": "1",
            "demographics": {"age": 50, "sex": "F", "subject_id": "hidden"},
            "admission": {"admission_type": "EMERGENCY", "insurance": "hidden"},
            "diagnoses": ["hidden"],
            "turns": [
                {
                    "turn_id": tid,
                    "timestamp": f"2137-01-0{tid} 00:00:00",
                    "time_since_admit_hours": (tid - 1) * 24,
                    "turn_type": "initial" if tid == 1 else "monitoring",
                    "decision_point": f"Assess observation {tid}.",
                    "available_data": {"observation": tid},
                    "ground_truth_actions": [f"Recorded action {tid}"]
                    if tid != 2
                    else [],
                }
                for tid in range(1, 5)
            ],
        }
    )


def test_context_history_boundaries_and_source_copy(episode: Episode) -> None:
    assert build_context(episode, 1)["history"] == []
    context = build_context(episode, 3)
    assert [row["turn"]["turn_id"] for row in context["history"]] == [1, 2]
    assert context["history"][0]["ground_truth_actions"] == ["Recorded action 1"]
    assert context["history"][1]["ground_truth_actions"] == []
    assert "ground_truth_actions" not in context["current_turn"]
    assert "hidden" not in json.dumps(context)
    context["history"][0]["ground_truth_actions"].append("changed")
    context["current_turn"]["available_data"]["observation"] = 99
    assert episode.ground_truth(1) == ["Recorded action 1"]
    assert episode.agent_turn(3)["available_data"]["observation"] == 3


@pytest.mark.parametrize(
    "case",
    ["current_gt", "future", "duplicate", "clock", "observation", "patient_extra"],
)
def test_context_rejects_unsafe_structure(episode: Episode, case: str) -> None:
    context = build_context(episode, 3)
    if case == "current_gt":
        context["current_turn"]["ground_truth_actions"] = ["leak"]
    elif case == "future":
        context["history"][0]["turn"]["turn_id"] = 4
    elif case == "duplicate":
        context["history"].append(copy.deepcopy(context["history"][-1]))
    elif case == "clock":
        context["history"][0]["turn"]["time_since_admit_hours"] = 99
    elif case == "observation":
        context["history"][0]["turn"]["available_data"] = {"hours_from_admit": 99}
    else:
        context["patient_context"]["diagnoses"] = ["leak"]
    with pytest.raises(ValueError):
        validate_context(context)


@pytest.fixture()
def exported(tmp_path: Path, episode: Episode) -> Namespace:
    source = tmp_path / "source.json"
    write_json(source, episode._benchmark)
    prepared = runner.prepare_cases(source)
    assert [case["turn_id"] for case in prepared["cases"]] == [1, 3, 4]
    write_json(tmp_path / "cases.json", prepared)
    records = {}
    for case in prepared["cases"]:
        tid = case["turn_id"]
        if tid == 4:
            records[str(tid)] = {"generation_skip": {"reason": "Offline exclusion"}}
            continue
        records[str(tid)] = {
            "turn_id": tid,
            "item": {
                "turn_id": tid,
                "stem": "Which action is most appropriate?",
                "selected_gt_action_exact": case["ground_truth_actions"][0],
                "key_option_text": f"Neutral action {tid}",
                "key_effect": "Effect",
                "distractors": synthetic_distractors(case),
            },
        }
    write_json(tmp_path / "checkpoint.json", {"patient_id": "1", "results": records})
    args = Namespace(
        stage="export",
        patient_id="1",
        cases=tmp_path / "cases.json",
        checkpoint=tmp_path / "checkpoint.json",
        questions=tmp_path / "questions.json",
        answer_sheet=tmp_path / "sheet.json",
        contexts=tmp_path / "contexts.json",
        max_items=None,
        track="historical_gt_exploratory",
        seed=1,
    )
    runner.run_blind_stage(args)
    return args


def test_export_retains_unlabeled_history_and_isolates_generation(
    exported: Namespace,
) -> None:
    contexts = json.loads(exported.contexts.read_text(encoding="utf-8"))
    assert [item["turn_id"] for item in contexts["items"]] == [1, 3]
    assert [h["turn"]["turn_id"] for h in contexts["items"][1]["history"]] == [1, 2]
    case = runner.load_cases(exported.cases, "1")[1]
    _, prompt = runner.generate_prompt(case, track="historical_gt_exploratory")
    assert "history_context" not in prompt
    assert "Recorded action 1" not in prompt
    assert "Recorded action 4" not in prompt
    assert "Recorded action 3" in prompt
    with pytest.raises(ValueError, match="already exist"):
        runner.run_blind_stage(exported)


@pytest.mark.parametrize(
    "case", ["order", "patient", "fingerprint", "extra", "missing"]
)
def test_context_set_matches_frozen_questions(exported: Namespace, case: str) -> None:
    contexts = json.loads(exported.contexts.read_text(encoding="utf-8"))
    if case == "order":
        contexts["items"].reverse()
    elif case == "patient":
        contexts["patient_id"] = "wrong"
    elif case == "fingerprint":
        contexts["questions_sha256"] = "0" * 64
    elif case == "extra":
        contexts["answer_key"] = "leak"
    else:
        contexts["items"].pop()
    with pytest.raises(ValueError):
        validate_context_set(contexts, load_questions(exported.questions), "1")


def test_history_test_resume_score_and_drift(
    exported: Namespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    args = copy.copy(exported)
    sheet_path = args.answer_sheet
    contexts_path = args.contexts
    seen = []

    def fake_invoke(model: str, system: str, prompt: str, **kwargs: object) -> str:
        payload = json.loads(prompt.split("\n", 1)[1])
        context = payload["clinical_context"]
        tid = context["turn_id"]
        assert [h["turn"]["turn_id"] for h in context["history"]] == list(range(1, tid))
        assert "ground_truth_actions" not in context["current_turn"]
        assert "Use only the facts in the stem" not in system
        assert kwargs["codex_node"] == Path("node.exe")
        assert kwargs["codex_cli"] == Path("codex.js")
        seen.append(tid)
        return '{"answer":"A","brief_reason":"Offline fixture justification."}'

    monkeypatch.setattr(runner, "invoke_codex", fake_invoke)
    args.stage = "test"
    args.cases = args.checkpoint = args.answer_sheet = args.output = None
    args.answers = tmp_path / "answers.json"
    args.test_mode = "history_gt"
    args.context_mode = "independent"
    args.force = False
    args.agent_model = "offline"
    args.codex_node = Path("node.exe")
    args.codex_cli = Path("codex.js")
    args.temp_dir = tmp_path
    runner.run_blind_stage(args)
    runner.run_blind_stage(args)
    assert seen == [1, 3]
    original = json.loads(contexts_path.read_text(encoding="utf-8"))
    changed = copy.deepcopy(original)
    changed["items"][1]["history"][0]["ground_truth_actions"].append("changed")
    write_json(contexts_path, changed)
    with pytest.raises(ValueError, match="resume"):
        runner.run_blind_stage(args)
    write_json(contexts_path, original)
    args.test_mode, args.contexts = "question_only", None
    with pytest.raises(ValueError, match="resume"):
        runner.run_blind_stage(args)
    args.stage, args.test_mode, args.contexts = "score", "history_gt", contexts_path
    args.answer_sheet, args.output = sheet_path, tmp_path / "score.json"
    args.allow_partial = False
    runner.run_blind_stage(args)
    score = json.loads(args.output.read_text(encoding="utf-8"))
    assert score["test_mode"] == "history_gt"
    assert score["contexts_sha256"] == fingerprint(original)
    assert score["num_valid_responses"] == 2
    write_json(contexts_path, changed)
    with pytest.raises(ValueError, match="fingerprints"):
        runner.run_blind_stage(args)


def test_same_goal_generation_and_audit_contract(episode: Episode) -> None:
    case = {
        "turn_id": 3,
        "agent_view": episode.agent_view(3, current_turn=3),
        "ground_truth_actions": episode.ground_truth(3),
        "history_context": build_context(episode, 3),
    }
    system, prompt = runner.generate_prompt(case, track="historical_gt_exploratory")
    payload = json.loads(prompt)
    assert "stem" not in payload["schema"]
    assert runner.FIXED_QUESTION_STEM in system
    assert "same clinical goal" in system
    assert "Absence of documentation is not proof" in system
    assert "insufficient_evidence" in system
    assert "history_context" not in payload
    assert "Recorded action 1" not in prompt
    distractors = payload["schema"]["distractors"]
    assert len(distractors) == 3
    assert all({"difficulty_pattern", "why_less_appropriate"} <= set(row) for row in distractors)
    system, prompt = runner.audit_prompt(case, {"stem": runner.FIXED_QUESTION_STEM})
    assert "exactly one context-specific trap" in system
    assert "use of GT as proof of superiority" in system
    schema = json.loads(prompt)["schema"]
    assert {"single_answer_structure_ok", "exactly_one_supported_trap"} <= set(schema)
    fields = schema["distractor_audit"][0]
    assert {"same_goal_and_plausible", "evidence_paths_and_values"} <= set(fields)


@pytest.mark.parametrize("model_stem", [None, "An unsolicited prospective stem?"])
def test_generation_uses_fixed_stem_and_three_distractors(
    episode: Episode, monkeypatch: pytest.MonkeyPatch, model_stem: str | None
) -> None:
    case = {
        "turn_id": 3,
        "agent_view": episode.agent_view(3, current_turn=3),
        "ground_truth_actions": episode.ground_truth(3),
    }
    response = {
        "turn_id": 3,
        "item_status": "ready",
        "selected_gt_action_exact": "Recorded action 3",
        "key_option_text": "Neutral action",
        "distractors": synthetic_distractors(case),
    }
    if model_stem is not None:
        response["stem"] = model_stem
    monkeypatch.setattr(runner, "model_call", lambda *a, **kw: json.dumps(response))
    monkeypatch.setattr(runner, "persist_progress", lambda *a: None)
    args = Namespace(
        stage="generate", context_mode="independent", patient_id="1",
        select_model="offline", track="historical_gt_exploratory",
    )
    state = {}
    runner.run_api_stage(args, [case], state)
    record = state["results"]["3"]
    assert record["item"]["stem"] == runner.FIXED_QUESTION_STEM
    assert record["generation_stem_protocol"] == "fixed-present-question-v1"
    assert record["generation_distractor_protocol"] == "mcq-difficulty-upgrader-few-shot-v3"
    assert record["item"]["distractors"] == response["distractors"]
