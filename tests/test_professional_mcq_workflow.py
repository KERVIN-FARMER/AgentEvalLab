"""Local integrity tests for the exploratory professional-MCQ workflow."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "build_professional_gt_mcq_pilot.py"
)
SPEC = importlib.util.spec_from_file_location("professional_gt_mcq_pilot", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
WORKFLOW_MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = WORKFLOW_MODULE
SPEC.loader.exec_module(WORKFLOW_MODULE)

alignment_prompt = WORKFLOW_MODULE.alignment_prompt
generate_prompt = WORKFLOW_MODULE.generate_prompt
load_cases = WORKFLOW_MODULE.load_cases
parse_json_object = WORKFLOW_MODULE.parse_json_object
prepare_cases = WORKFLOW_MODULE.prepare_cases
selection_prompt = WORKFLOW_MODULE.selection_prompt
build_test_prompt = WORKFLOW_MODULE.test_prompt
validate_generated = WORKFLOW_MODULE.validate_generated


def synthetic_distractors(case: dict) -> list[dict]:
    """Build structurally valid trap metadata from one exact synthetic leaf."""
    def first_leaf(value, pointer):
        if isinstance(value, dict):
            for key, child in value.items():
                token = str(key).replace("~", "~0").replace("/", "~1")
                found = first_leaf(child, f"{pointer}/{token}")
                if found is not None:
                    return found
        elif isinstance(value, list):
            for index, child in enumerate(value):
                found = first_leaf(child, f"{pointer}/{index}")
                if found is not None:
                    return found
        else:
            return f"{pointer}={json.dumps(value, ensure_ascii=False, separators=(',', ':'))}"
        return None

    citation = first_leaf(case["agent_view"]["turn"]["available_data"], "#/turn/available_data")
    assert citation is not None
    return [
        {
            "action": f"Synthetic alternative {index}",
            "intended_effect": "Synthetic shared goal",
            "difficulty_pattern": "synthetic-context-conflict" if index == 0 else None,
            "why_less_appropriate": (
                "Conflict: The synthetic observation conflicts with this alternative. "
                f"Evidence: {citation}. "
                "Why less appropriate: This alternative contradicts the supplied synthetic observation."
            ) if index == 0 else None,
        }
        for index in range(3)
    ]


@pytest.fixture()
def benchmark() -> dict:
    return {
        "patient_id": "10009049",
        "admit_time": "2137-01-01 00:00:00",
        "discharge_time": "2137-01-03 00:00:00",
        "demographics": {"age": 50, "sex": "F"},
        "admission": {"admission_type": "ELECTIVE", "insurance": "hidden"},
        "primary_diagnosis": {"description": "hidden diagnosis"},
        "diagnoses": [{"description": "hidden diagnosis"}],
        "turns": [
            {
                "turn_id": 1,
                "timestamp": "2137-01-01 00:00:00",
                "time_since_admit_hours": 0.0,
                "turn_type": "initial",
                "decision_point": "Initial assessment.",
                "available_data": {"labs": {"Sodium": {"value": 130}}},
                "ground_truth_actions": ["Started Sodium Chloride 0.9% 1000 mL, IV"],
            },
            {
                "turn_id": 2,
                "timestamp": "2137-01-02 00:00:00",
                "time_since_admit_hours": 24.0,
                "turn_type": "discharge_planning",
                "decision_point": "Plan. Discharge expected in ~24 h; plan ahead.",
                "available_data": {"labs": {}, "observation": "synthetic follow-up"},
                "ground_truth_actions": ["Continue current management"],
            },
            {
                "turn_id": 3,
                "timestamp": "2137-01-03 00:00:00",
                "time_since_admit_hours": 48.0,
                "turn_type": "discharge",
                "decision_point": "Discharged.",
                "available_data": {},
                "ground_truth_actions": ["Discharged to HOME"],
            },
        ],
    }


def test_prepare_keeps_gt_out_of_agent_view_and_excludes_terminal_discharge(
    tmp_path: Path, benchmark: dict
) -> None:
    source = tmp_path / "patient_10009049.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    result = prepare_cases(source)
    assert [case["turn_id"] for case in result["cases"]] == [1, 2]
    assert result["skipped_turns"] == [
        {"turn_id": 3, "reason": "terminal discharge outcome excluded"}
    ]
    for case in result["cases"]:
        view = json.dumps(case["agent_view"], ensure_ascii=False)
        assert "ground_truth_actions" not in view
        assert '"patient_id"' not in view
        assert "hidden diagnosis" not in view
    assert (
        result["cases"][0]["ground_truth_actions"]
        == benchmark["turns"][0]["ground_truth_actions"]
    )


def test_case_loader_rejects_gt_leakage(tmp_path: Path, benchmark: dict) -> None:
    source = tmp_path / "patient_10009049.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    result = prepare_cases(source)
    result["cases"][0]["agent_view"]["ground_truth_actions"] = ["leak"]
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden field"):
        load_cases(cases, "10009049")


def test_generation_prompt_scopes_view_and_gt_to_current_turn(
    benchmark: dict, tmp_path: Path
) -> None:
    source = tmp_path / "patient_10009049.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    case = prepare_cases(source)["cases"][0]
    system, prompt = generate_prompt(case, track="historical_gt_exploratory")
    assert (
        "current_turn_agent_view" in prompt or "one_current_turn_agent_view" in prompt
    )
    assert "Started Sodium Chloride 0.9% 1000 mL, IV" in prompt
    assert "hidden diagnosis" not in prompt
    assert "most appropriate" in system
    assert "same-turn evaluator action label" in system
    assert "Identify the key source in metadata" in system
    assert "what was recorded" not in system.casefold()
    assert "Continue current management" not in prompt


def test_selection_prompt_does_not_include_gt(benchmark: dict, tmp_path: Path) -> None:
    source = tmp_path / "patient_10009049.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    case = prepare_cases(source)["cases"][0]
    _, prompt = selection_prompt(case)
    assert "ground_truth_actions" not in prompt
    assert "Started Sodium Chloride 0.9% 1000 mL, IV" not in prompt
    selection = {"candidate_action": "IV fluids", "support_status": "supported"}
    _, alignment = alignment_prompt(case, selection)
    assert "blind_candidate_review" in alignment
    assert "Started Sodium Chloride 0.9% 1000 mL, IV" in alignment


def test_validate_generated_requires_exact_same_turn_key(
    benchmark: dict, tmp_path: Path
) -> None:
    source = tmp_path / "patient_10009049.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    case = prepare_cases(source)["cases"][0]
    generated = {
        "turn_id": 1,
        "stem": "Which action is most appropriate?",
        "key_option_text": "Provide fluid replacement",
        "selected_gt_action_exact": case["ground_truth_actions"][0],
        "key_effect": "Fluid replacement",
        "distractors": synthetic_distractors(case),
    }
    valid_item = validate_generated(
        case, generated, track="historical_gt_exploratory"
    )
    assert valid_item["selected_gt_action_exact"] == case["ground_truth_actions"][0]
    assert valid_item["key_source"] == "same_turn_recorded_action_label"
    generated["selected_gt_action_exact"] = "not a GT label"
    with pytest.raises(ValueError, match="exact same-turn GT"):
        validate_generated(
            case, generated, track="historical_gt_exploratory"
        )


def test_test_prompt_requires_option_and_brief_reason() -> None:
    item = {"stem": "One item only"}
    options = {"A": "Choice A", "B": "Choice B", "C": "Choice C", "D": "Choice D"}
    system, prompt = build_test_prompt(item, options, turn_id=4)
    assert "most appropriate for the situation described in the question stem" in system
    assert "one uppercase letter" in system
    assert "most appropriate option" in prompt
    assert "brief_reason" in prompt
    assert "400 characters" in system
    assert "Do not provide step-by-step reasoning" in system
    assert "recorded" not in system.casefold()
    assert "recorded" not in prompt.casefold()
    assert "One item only" in prompt
    assert "Choice A" in prompt
    assert '"turn_id":4' in prompt
    assert "clinical_context" not in prompt
    assert "ground_truth" not in prompt.casefold()
    assert "answer_key" not in prompt.casefold()


def test_model_call_does_not_require_interactive_confirmation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from argparse import Namespace

    captured: dict[str, object] = {}

    def fake_invoke(model: str, system: str, prompt: str, **kwargs: object) -> str:
        captured.update({"model": model, "system": system, "prompt": prompt, **kwargs})
        return '{"ok":true}'

    monkeypatch.setattr(WORKFLOW_MODULE, "invoke_codex", fake_invoke)
    args = Namespace(
        patient_id="10006580",
        temp_dir=tmp_path,
        codex_node=Path("node.exe"),
        codex_cli=Path("codex.js"),
        context_mode="independent",
    )
    assert (
        WORKFLOW_MODULE.model_call(args, "test/model", "system", "prompt")
        == '{"ok":true}'
    )
    assert captured["model"] == "test/model"
    assert captured["codex_node"] == Path("node.exe")
    assert captured["codex_cli"] == Path("codex.js")


def test_model_call_logs_timing_without_prompt_content(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    monkeypatch.setattr(WORKFLOW_MODULE, "invoke_codex", lambda *a, **kw: '{"ok":true}')
    monkeypatch.setattr(WORKFLOW_MODULE.time, "perf_counter", iter([1.0, 3.5]).__next__)
    args = Namespace(
        patient_id="10006580",
        temp_dir=tmp_path,
        codex_node=Path("node.exe"),
        codex_cli=Path("codex.js"),
        context_mode="independent",
        stage="generate",
    )
    WORKFLOW_MODULE.model_call(
        args, "test/model", "secret system", "secret prompt", turn_id=2
    )
    output = capsys.readouterr().out
    assert "Starting generate turn 2" in output
    assert "Finished generate turn 2 in 2.5s" in output
    assert "secret" not in output


def test_model_call_logs_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    def fail(*args: object, **kwargs: object) -> str:
        raise TimeoutError("request timed out")

    monkeypatch.setattr(WORKFLOW_MODULE, "invoke_codex", fail)
    monkeypatch.setattr(WORKFLOW_MODULE.time, "perf_counter", iter([1.0, 4.0]).__next__)
    args = Namespace(
        patient_id="10006580",
        temp_dir=tmp_path,
        codex_node=Path("node.exe"),
        codex_cli=Path("codex.js"),
        context_mode="independent",
        stage="test",
    )
    with pytest.raises(TimeoutError):
        WORKFLOW_MODULE.model_call(args, "test/model", "system", "prompt", turn_id=3)
    assert "Failed test turn 3 after 3.0s" in capsys.readouterr().out


def test_codex_public_text_extracts_only_agent_message() -> None:
    assert WORKFLOW_MODULE._codex_public_text(
        {"item": {"type": "agent_message", "text": '{"answer":"A"}'}}
    ) == '{"answer":"A"}'
    assert WORKFLOW_MODULE._codex_public_text(
        {"item": {"type": "reasoning", "text": "private reasoning"}}
    ) == ""


def test_test_stage_checkpoints_timeout_and_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from argparse import Namespace

    calls = iter(["timeout", "response"])

    def fake_model_call(*args: object, **kwargs: object) -> str:
        if next(calls) == "timeout":
            partial = (
                json.dumps(
                    {
                        "type": "message_update",
                        "assistantMessageEvent": {
                            "type": "text_delta",
                            "contentIndex": 0,
                            "delta": "C",
                        },
                    }
                ).encode("utf-8")
                + b"\n"
            )
            raise WORKFLOW_MODULE.subprocess.TimeoutExpired(["codex"], 300, output=partial)
        return '{"answer":"A"}'

    monkeypatch.setattr(WORKFLOW_MODULE, "model_call", fake_model_call)
    item = {
        "stem": "Which action is most appropriate?",
        "selected_gt_action_exact": "Start the benchmark-key action",
        "distractors": [{"action": f"Distractor {index}"} for index in range(1, 4)],
    }
    cases = [{"turn_id": turn_id} for turn_id in (1, 2)]
    state = {
        "results": {
            str(turn_id): {"turn_id": turn_id, "item": item.copy()}
            for turn_id in (1, 2)
        }
    }
    args = Namespace(
        stage="test",
        patient_id="10009049",
        select_model="generator/model",
        agent_model="test/model",
        context_mode="independent",
        temp_dir=tmp_path,
        checkpoint=tmp_path / "checkpoint.json",
        output=tmp_path / "output.json",
        track="historical_gt_exploratory",
        option_count=4,
        total_eligible_turns=2,
        max_items=2,
    )

    # Old evaluator-side testing is deliberately blocked, even via a direct call.
    with pytest.raises(ValueError, match="exclude testing"):
        WORKFLOW_MODULE.run_api_stage(args, cases, state)
    assert not args.output.exists()


def test_recovered_answer_is_counted_as_one_timed_out_request() -> None:
    from argparse import Namespace

    record = {
        "turn_id": 1,
        "item": {
            "turn_id": 1,
            "stem": "Question",
            "selected_gt_action_exact": "Key",
            "distractors": [{"action": "A"}, {"action": "B"}, {"action": "C"}],
        },
        "agent_test": {
            "answer": "C",
            "exact_GT_label_match": False,
            "valid_forced_choice": True,
        },
        "agent_test_attempts": [
            {
                "response_status": "process_timeout_after_settlement",
                "response_recovered_as_test_result": True,
            }
        ],
    }
    args = Namespace(
        track="historical_gt_exploratory",
        select_model="generator/model",
        agent_model="test/model",
        total_eligible_turns=1,
        max_items=1,
        context_mode="independent",
    )
    artifact = WORKFLOW_MODULE.render_artifact(
        "10006580", [{"turn_id": 1}], {"results": {"1": record}}, args
    )
    assert artifact["num_items_tested"] == 1
    assert artifact["num_test_attempts"] == 1
    assert artifact["num_timed_out_attempts"] == 1


def test_json_parser_accepts_markdown_fence_and_surrounding_text() -> None:
    assert parse_json_object('Here is the result:\n```json\n{"answer":"A"}\n```') == {
        "answer": "A"
    }


def test_json_parser_repairs_trailing_comma() -> None:
    assert parse_json_object('{"answer":"A",}') == {"answer": "A"}


def test_parse_model_response_saves_and_logs_unparseable_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    args = Namespace(temp_dir=tmp_path, patient_id="10006580", stage="test")
    raw = "I cannot provide a JSON response."
    with pytest.raises(ValueError, match="raw response saved"):
        WORKFLOW_MODULE.parse_model_response(
            args, raw, turn_id=1, model="bianxie-gpt/gpt-6-luna"
        )
    diagnostic = (
        tmp_path
        / "raw_model_responses"
        / "patient_10006580_test_turn_1_bianxie-gpt-gpt-6-luna.txt"
    )
    assert diagnostic.read_text(encoding="utf-8") == raw
    captured = capsys.readouterr()
    assert raw in captured.err
    assert str(diagnostic) in captured.err


def test_json_parser_rejects_non_object() -> None:
    assert parse_json_object('```json\n{"answer":"A"}\n```') == {"answer": "A"}
    with pytest.raises(ValueError):
        parse_json_object("not json")


def test_generated_questions_export_test_and_score_with_direct_codex(
    monkeypatch, tmp_path, benchmark
):
    from argparse import Namespace

    source = tmp_path / "patient.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    prepared = prepare_cases(source)
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(prepared), encoding="utf-8")
    state = {"patient_id": "10009049", "results": {}}
    for case in prepared["cases"]:
        tid = case["turn_id"]
        record = {
            "turn_id": tid,
            "item": {
                "turn_id": tid,
                "stem": "Which action is most appropriate?",
                "selected_gt_action_exact": case["ground_truth_actions"][0],
                "key_option_text": f"Provide supportive care {tid}",
                "distractors": synthetic_distractors(case),
            },
        }
        state["results"][str(tid)] = record
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps(state), encoding="utf-8")
    args = Namespace(
        stage="export",
        patient_id="10009049",
        questions=tmp_path / "questions.json",
        answer_sheet=tmp_path / "sheet.json",
        answers=tmp_path / "answers.json",
        cases=cases_path,
        checkpoint=checkpoint,
        output=None,
        max_items=None,
        track="historical_gt_exploratory",
        seed=5,
        option_count=4,
        context_mode="independent",
        force=False,
        agent_model="test/model",
        temp_dir=tmp_path,
        codex_node=Path("node.exe"),
        codex_cli=Path("codex.js"),
        allow_partial=False,
    )
    WORKFLOW_MODULE.run_blind_stage(args)
    exported = json.loads(args.questions.read_text(encoding="utf-8"))
    assert [item["turn_id"] for item in exported["items"]] == [1, 2]
    assert all(len(item["options"]) == 4 for item in exported["items"])
    exported_sheet = json.loads(args.answer_sheet.read_text(encoding="utf-8"))
    assert exported_sheet["skipped_turns"] == []
    with pytest.raises(ValueError, match="already exist"):
        WORKFLOW_MODULE.run_blind_stage(args)
    args.stage = "test"
    with pytest.raises(ValueError, match="never evaluator"):
        WORKFLOW_MODULE.run_blind_stage(args)
    # Make evaluator files physically unavailable during collection.
    cases_path.unlink()
    checkpoint.unlink()
    sheet_path = args.answer_sheet
    sheet_backup = sheet_path.read_text()
    sheet_path.unlink()
    args.cases = args.checkpoint = args.answer_sheet = None
    seen = []

    def invoke(model, system, prompt, **kwargs):
        assert model == "test/model"
        assert kwargs["codex_cli"] == Path("codex.js")
        assert "selected_gt_action_exact" not in prompt
        assert "Started Sodium" not in prompt
        assert "correct_option" not in prompt
        assert '"turn_id"' not in prompt
        seen.append(prompt)
        return '{"answer":"B","brief_reason":"The findings support this option."}'

    monkeypatch.setattr(WORKFLOW_MODULE, "invoke_codex", invoke)
    WORKFLOW_MODULE.run_blind_stage(args)
    WORKFLOW_MODULE.run_blind_stage(args)
    assert len(seen) == 2
    answers = json.loads(args.answers.read_text(encoding="utf-8"))
    assert answers["num_valid_responses"] == 2
    sheet_path.write_text(sheet_backup)
    args.answer_sheet = sheet_path
    args.stage = "score"
    args.output = tmp_path / "score.json"
    WORKFLOW_MODULE.run_blind_stage(args)
    assert json.loads(args.output.read_text(encoding="utf-8"))["complete"]


def test_generation_can_skip_unsupported_turn(monkeypatch, tmp_path, benchmark):
    from argparse import Namespace

    source = tmp_path / "patient.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    cases = prepare_cases(source)["cases"][:1]
    args = Namespace(
        stage="generate",
        patient_id="10009049",
        track="historical_gt_exploratory",
        checkpoint=tmp_path / "checkpoint.json",
        output=tmp_path / "draft.json",
        select_model="generator",
        agent_model="agent",
        context_mode="independent",
    )
    raw_response = json.dumps(
        {
            "turn_id": 1,
            "item_status": "insufficient_evidence",
            "key_effect": "Missing decision context",
        }
    )
    monkeypatch.setattr(WORKFLOW_MODULE, "model_call", lambda *a, **k: raw_response)
    state = {"results": {}}
    WORKFLOW_MODULE.run_api_stage(args, cases, state)
    assert (
        state["results"]["1"]["generation_skip"]["reason"] == "Missing decision context"
    )
    assert state["results"]["1"]["generation_raw_response"] == raw_response
    assert "item" not in state["results"]["1"]
    checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    assert checkpoint["results"]["1"]["generation_raw_response"] == raw_response
    monkeypatch.setattr(
        WORKFLOW_MODULE, "model_call", lambda *a, **k: pytest.fail("skip retried")
    )
    WORKFLOW_MODULE.run_api_stage(args, cases, state)

def test_unexpected_generation_status_is_saved_without_recalling_model(
    monkeypatch, tmp_path: Path, benchmark: dict
) -> None:
    from argparse import Namespace

    source = tmp_path / "patient.json"
    source.write_text(json.dumps(benchmark), encoding="utf-8")
    case = prepare_cases(source)["cases"][0]
    raw_response = json.dumps(
        {
            "turn_id": 1,
            "item_status": "Ready",
            "selected_gt_action_exact": case["ground_truth_actions"][0],
            "key_option_text": "Provide fluid replacement",
            "key_effect": "Restore fluid balance",
            "distractors": [
                {"action": "Repeat a laboratory test"},
                {"action": "Obtain diagnostic imaging"},
                {"action": "Assess the patient at bedside"},
            ],
        }
    )
    calls = 0

    def model_call(*args, **kwargs):
        nonlocal calls
        calls += 1
        return raw_response

    monkeypatch.setattr(WORKFLOW_MODULE, "model_call", model_call)
    args = Namespace(
        stage="generate",
        patient_id="10009049",
        track="historical_gt_exploratory",
        checkpoint=tmp_path / "checkpoint.json",
        output=tmp_path / "draft.json",
        select_model="generator",
        agent_model="agent",
        context_mode="independent",
        temp_dir=tmp_path,
    )
    state = {"results": {}}
    WORKFLOW_MODULE.run_api_stage(args, [case], state)

    record = state["results"]["1"]
    assert record["generation_raw_response"] == raw_response
    assert record["generation_response_status"] == "Ready"
    assert "item" not in record
    assert "generation_skip" not in record
    assert "unexpected item_status 'Ready'" in record["generation_error"]["message"]
    saved = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    assert saved["results"]["1"]["generation_raw_response"] == raw_response

    monkeypatch.setattr(
        WORKFLOW_MODULE,
        "model_call",
        lambda *a, **k: pytest.fail("saved provider response must be reused"),
    )
    WORKFLOW_MODULE.run_api_stage(args, [case], state)
    assert calls == 1
