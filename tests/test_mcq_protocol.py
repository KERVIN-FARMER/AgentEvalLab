"""Offline tests of frozen question boundaries and post-collection scoring."""

from __future__ import annotations

import copy
import json
import subprocess

import pytest

from medharnessbench.mcq_protocol import (
    answer_letter,
    collect_answers,
    export_questions,
    fingerprint,
    option_reason,
    score_answers,
    validate_prospective_stem,
    validate_questions,
)


@pytest.fixture()
def frozen():
    records = [
        {
            "turn_id": tid,
            "item": {
                "stem": "The patient has a new clinical finding. Which action is most appropriate?",
                "selected_gt_action_exact": f"hidden recorded action {tid}",
                "key_option_text": "Provide fluid replacement",
                "distractors": [
                    {"action": text}
                    for text in (
                        "Obtain diagnostic imaging",
                        "Repeat laboratory testing",
                        "Request specialist consultation",
                    )
                ],
            },
        }
        for tid in range(1, 18)
    ]
    return export_questions("10006580", records, seed=52)


def test_export_is_key_free_balanced_and_reproducible(frozen):
    questions, sheet = frozen
    assert "hidden recorded action" not in json.dumps(questions)
    assert sheet["questions_sha256"] == fingerprint(questions)
    counts = [
        sum(row["correct_option"] == letter for row in sheet["items"])
        for letter in "ABCD"
    ]
    assert max(counts) - min(counts) == 1
    validate_questions(questions)


def test_five_option_export_collect_and_score(tmp_path):
    records = [
        {
            "turn_id": tid,
            "item": {
                "stem": "The patient has a new clinical finding. Which action is most appropriate?",
                "selected_gt_action_exact": f"hidden recorded action {tid}",
                "key_option_text": f"Key action {tid}",
                "distractors": [
                    {"action": f"Alternative {index} for turn {tid}"}
                    for index in range(1, 5)
                ],
            },
        }
        for tid in range(1, 8)
    ]
    questions, sheet = export_questions("10006580", records, seed=15, option_count=5)
    assert all(
        [option["label"] for option in item["options"]] == list("ABCDE")
        for item in questions["items"]
    )
    assert all(len(item["options"]) == 5 for item in questions["items"])
    assert "hidden recorded action" not in json.dumps(questions)
    counts = [
        sum(row["correct_option"] == letter for row in sheet["items"])
        for letter in "ABCDE"
    ]
    assert max(counts) - min(counts) == 1
    assert option_reason(
        '{"answer":"E","brief_reason":"The findings support this option."}',
        option_count=5,
    ) == ("E", "The findings support this option.")
    assert option_reason(
        '{"answer":"E","brief_reason":"The findings support this option."}'
    ) == (None, None)

    output = tmp_path / "five_option_answers.json"
    answers = collect_answers(
        questions,
        output,
        patient_id="10006580",
        model="five-option-test",
        call=lambda _: (
            '{"answer":"E","brief_reason":"The findings support this option."}'
        ),
    )
    assert answers["protocol_version"] == "blind-independent-five-option-reason-v1"
    assert answers["response_format"]["answer"] == "A|B|C|D|E"
    score = score_answers(questions, sheet, answers)
    assert score["complete"] and score["num_valid_responses"] == 7
    assert score["exact_matches"] == sum(
        row["correct_option"] == "E" for row in sheet["items"]
    )


def test_question_set_cannot_mix_four_and_five_options(frozen):
    questions = json.loads(json.dumps(frozen[0]))
    questions["items"][1]["options"].append(
        {"label": "E", "text": "Fifth alternative"}
    )
    with pytest.raises(ValueError, match="same option count"):
        validate_questions(questions)


@pytest.mark.parametrize("option_count", [4, 5])
def test_multiple_letters_are_not_valid_answers(option_count):
    assert answer_letter('{"answer":"AB"}', option_count=option_count) is None
    assert answer_letter("AB", option_count=option_count) is None


@pytest.mark.parametrize("level", ["root", "item", "option"])
def test_rejects_any_extra_fields(frozen, level):
    questions = copy.deepcopy(frozen[0])
    target = {
        "root": questions,
        "item": questions["items"][0],
        "option": questions["items"][0]["options"][0],
    }[level]
    target["correct_option"] = "A"
    with pytest.raises(ValueError, match="only"):
        validate_questions(questions)


@pytest.mark.parametrize(
    "stem",
    [
        "Which action was recorded?",
        "Which action was documented?",
        "Which action most directly provides pressure support?",
        "What was ordered?",
    ],
)
def test_rejects_retrospective_and_effect_lookup_stems(stem):
    with pytest.raises(ValueError):
        validate_prospective_stem(stem)


def test_collect_resume_score_and_fingerprint(frozen, tmp_path):
    questions, sheet = frozen
    output = tmp_path / "answers.json"
    calls = []

    def call(item):
        assert set(item) == {"turn_id", "stem", "options"}
        calls.append(item["turn_id"])
        return '{"answer":"A","brief_reason":"The findings support this option."}'

    partial = collect_answers(
        questions, output, patient_id="10006580", model="test", call=call, max_items=3
    )
    assert calls == [1, 2, 3]
    with pytest.raises(ValueError, match="incomplete"):
        score_answers(questions, sheet, partial)
    assert (
        score_answers(questions, sheet, partial, allow_partial=True)["num_missing"]
        == 14
    )
    full = collect_answers(
        questions, output, patient_id="10006580", model="test", call=call
    )
    assert calls == list(range(1, 18))
    assert "correct_option" not in output.read_text(encoding="utf-8")
    score = score_answers(questions, sheet, full)
    assert score["complete"] and score["num_valid_responses"] == 17
    assert score["exact_matches"] == sum(
        row["correct_option"] == "A" for row in sheet["items"]
    )
    changed = copy.deepcopy(questions)
    changed["items"][0]["options"].reverse()
    with pytest.raises(ValueError):
        collect_answers(changed, output, patient_id="10006580", model="test", call=call)
    changed = copy.deepcopy(questions)
    changed["items"][0]["stem"] += " Additional fact."
    with pytest.raises(ValueError, match="fingerprint"):
        collect_answers(changed, output, patient_id="10006580", model="test", call=call)
    with pytest.raises(ValueError, match="model"):
        collect_answers(
            questions, output, patient_id="10006580", model="other", call=call
        )


def test_timeout_invalid_error_are_not_answers_or_retried(frozen, tmp_path):
    questions, sheet = frozen
    output = tmp_path / "answers.json"

    def call(item):
        if item["turn_id"] == 1:
            raise subprocess.TimeoutExpired("pi", 300, output=b"A")
        if item["turn_id"] == 2:
            return "I think A because it is better."
        raise RuntimeError("provider error")

    answers = collect_answers(
        questions, output, patient_id="10006580", model="test", call=call, max_items=3
    )
    assert [row["response_status"] for row in answers["answers"]] == [
        "timeout",
        "invalid_response",
        "error",
    ]
    assert all(row["answer"] is None for row in answers["answers"])
    resumed = collect_answers(
        questions,
        output,
        patient_id="10006580",
        model="test",
        call=lambda _: pytest.fail("attempts must not be retried"),
        max_items=3,
    )
    assert answers == resumed
    score = score_answers(questions, sheet, answers, allow_partial=True)
    assert score["exact_matches"] == 0
    assert score["exact_label_agreement_valid_responses"] is None


def test_retry_errors_only_retries_errors_and_omits_second_failure(frozen, tmp_path):
    questions, sheet = frozen
    output = tmp_path / "answers.json"

    def fail_first_three(item):
        if item["turn_id"] == 1:
            return "provider fail"
        if item["turn_id"] == 2:
            raise RuntimeError("provider error")
        return '{"answer":"A","brief_reason":"The findings support this option."}'

    initial = collect_answers(
        questions,
        output,
        patient_id="10006580",
        model="test",
        call=fail_first_three,
        max_items=3,
    )
    assert [row["response_status"] for row in initial["answers"]] == [
        "invalid_response",
        "error",
        "valid_choice",
    ]
    retried = []

    def succeed(item):
        retried.append(item["turn_id"])
        raise RuntimeError("retry still unavailable")

    final = collect_answers(
        questions,
        output,
        patient_id="10006580",
        model="test",
        call=succeed,
        retry_statuses={"error"},
    )
    assert retried == [2]
    assert final["num_attempted"] == 2
    assert final["num_errors"] == 0
    assert final["omitted_turn_ids"] == [2]
    assert final["answers"][0]["response_status"] == "invalid_response"
    assert all(row["turn_id"] != 2 for row in final["answers"])
    score = score_answers(questions, sheet, final, allow_partial=True)
    assert not score["complete"]
    assert score["num_omitted"] == 1
    assert score["num_items"] == 16
    assert score["num_missing"] == 14
    assert score["num_errors"] == 0


def test_interrupted_call_is_saved_before_provider_and_not_retried(frozen, tmp_path):
    questions, _ = frozen
    output = tmp_path / "answers.json"

    def call(_):
        saved = json.loads(output.read_text(encoding="utf-8"))
        assert saved["answers"][0]["response_status"] == "interrupted"
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        collect_answers(
            questions,
            output,
            patient_id="10006580",
            model="test",
            call=call,
            max_items=1,
        )
    resumed = collect_answers(
        questions,
        output,
        patient_id="10006580",
        model="test",
        call=lambda _: pytest.fail("interrupted call retried"),
        max_items=1,
    )
    assert resumed["num_interrupted"] == 1


def test_score_rejects_mapping_patient_and_duplicate_answers(frozen, tmp_path):
    questions, sheet = frozen
    answers = collect_answers(
        questions,
        tmp_path / "answers.json",
        patient_id="10006580",
        model="test",
        call=lambda _: (
            '{"answer":"B","brief_reason":"The findings support this option."}'
        ),
    )
    broken = copy.deepcopy(sheet)
    broken["items"][0]["key_option_text"] = "different"
    with pytest.raises(ValueError, match="mapping"):
        score_answers(questions, broken, answers)
    broken = copy.deepcopy(answers)
    broken["patient_id"] = "other"
    with pytest.raises(ValueError, match="patient_id"):
        score_answers(questions, sheet, broken)
    broken = copy.deepcopy(answers)
    broken["answers"].append(broken["answers"][0])
    with pytest.raises(ValueError, match="duplicate"):
        score_answers(questions, sheet, broken)
