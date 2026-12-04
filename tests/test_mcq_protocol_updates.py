"""Regression tests for public justifications, storage defaults, and stale audits."""

import copy
import json
from argparse import Namespace

import pytest
from test_professional_mcq_workflow import WORKFLOW_MODULE, prepare_cases

from medharnessbench.mcq_protocol import (
    RESPONSE_PROTOCOL,
    collect_answers,
    export_questions,
    fingerprint,
    option_reason,
    score_answers,
)


@pytest.fixture()
def records():
    return [
        {
            "turn_id": 1,
            "item": {
                "turn_id": 1,
                "stem": "Which action is most appropriate?",
                "selected_gt_action_exact": "Recorded action",
                "key_option_text": "Provide supportive care",
                "distractors": [
                    {"action": text}
                    for text in (
                        "Repeat laboratory testing",
                        "Obtain diagnostic imaging",
                        "Request specialist consultation",
                    )
                ],
            },
        }
    ]


@pytest.mark.parametrize(
    "raw",
    [
        "A",
        "A because it helps",
        '{"answer":"A"}',
        '{"answer":"A","brief_reason":""}',
        '{"answer":"AB","brief_reason":"Reason"}',
        '{"answer":"A","brief_reason":"Reason","extra":1}',
        json.dumps({"answer": "A", "brief_reason": "x" * 401}),
    ],
)
def test_new_format_rejects_missing_or_invalid_justification(raw):
    assert option_reason(raw) == (None, None)


def test_reason_saved_but_not_scored_and_old_protocol_not_resumed(records, tmp_path):
    questions, sheet = export_questions("1", records, seed=1)
    path = tmp_path / "answers.json"
    answers = collect_answers(
        questions,
        path,
        patient_id="1",
        model="test",
        call=lambda _: '{"answer":"A","brief_reason":"A brief public justification."}',
    )
    assert answers["protocol_version"] == RESPONSE_PROTOCOL
    assert answers["answers"][0]["brief_reason"] == "A brief public justification."
    score = score_answers(questions, sheet, answers)
    changed = copy.deepcopy(answers)
    changed["answers"][0]["brief_reason"] = "A different justification."
    assert (
        score_answers(questions, sheet, changed)["exact_matches"]
        == score["exact_matches"]
    )
    assert score["reasoning_scored"] is False
    changed["protocol_version"] = "blind-independent-v1"
    changed["answers"][0].pop("brief_reason")
    path.write_text(json.dumps(changed), encoding="utf-8")
    assert score_answers(questions, sheet, changed)["num_valid_responses"] == 1
    with pytest.raises(ValueError, match="protocol"):
        collect_answers(
            questions,
            path,
            patient_id="1",
            model="test",
            call=lambda _: pytest.fail("legacy run resumed"),
        )


@pytest.mark.parametrize(
    "stage", ["prepare", "generate", "audit", "export", "test", "score"]
)
def test_pilot_defaults_preserve_blind_boundary(stage, tmp_path):
    args = Namespace(
        stage=stage,
        patient_id="1",
        artifact_dir=tmp_path,
        cases=None,
        checkpoint=None,
        output=None,
        questions=None,
        answer_sheet=None,
        answers=None,
    )
    WORKFLOW_MODULE.apply_artifact_defaults(args)
    if stage == "test":
        assert args.cases is args.checkpoint is args.output is args.answer_sheet is None
        assert args.questions == tmp_path / "test_input/questions.keyfree.json"
        assert args.answers == tmp_path / "blind_answers/answers.option_reason.json"
    else:
        assert args.cases == tmp_path / "evaluator/cases.json"


def test_audit_fingerprint_surfaces_staleness(records):
    record = records[0]
    record["audit"] = {"status": "pass"}
    record["audit_item_sha256"] = fingerprint(record["item"])
    _, sheet = export_questions("1", records, seed=1)
    assert sheet["item_reviews"][0]["audit_matches_current_item"] is True
    record["item"]["stem"] = (
        "A new observation is available. Which action is most appropriate?"
    )
    _, sheet = export_questions("1", records, seed=1)
    assert sheet["item_reviews"][0]["audit_matches_current_item"] is False


def test_audit_rechecks_changes_and_skips_excluded(monkeypatch, tmp_path):
    benchmark = {
        "patient_id": "1",
        "admit_time": "2137-01-01 00:00:00",
        "turns": [
            {
                "turn_id": 1,
                "timestamp": "2137-01-01 00:00:00",
                "turn_type": "initial",
                "available_data": {},
                "ground_truth_actions": ["Recorded action"],
            }
        ],
    }
    source = tmp_path / "patient.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    cases = prepare_cases(source)["cases"]
    item = {"stem": "Which action is most appropriate?"}
    state = {
        "results": {"1": {"turn_id": 1, "item": item, "audit": {"status": "pass"}}}
    }
    args = Namespace(
        stage="audit",
        patient_id="1",
        track="historical_gt_exploratory",
        checkpoint=tmp_path / "checkpoint.json",
        output=tmp_path / "draft.json",
        select_model="generator",
        agent_model="test",
        context_mode="independent",
    )
    calls = []

    def call(*a, **k):
        calls.append(1)
        return '{"status":"pass"}'

    monkeypatch.setattr(WORKFLOW_MODULE, "model_call", call)
    WORKFLOW_MODULE.run_api_stage(args, cases, state)
    WORKFLOW_MODULE.run_api_stage(args, cases, state)
    assert len(calls) == 1
    item["stem"] = "A new fact. Which action is most appropriate?"
    WORKFLOW_MODULE.run_api_stage(args, cases, state)
    assert len(calls) == 2
    state["results"]["1"]["generation_skip"] = {"reason": "Excluded"}
    item["stem"] = "Another fact. Which action is most appropriate?"
    WORKFLOW_MODULE.run_api_stage(args, cases, state)
    assert len(calls) == 2
