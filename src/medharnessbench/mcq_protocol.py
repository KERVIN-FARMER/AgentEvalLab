"""Local artifact boundaries for independent, key-free MCQ administration.

No model client or evaluator data is imported by the blind collection functions.
Fingerprints detect accidental artifact drift, not malicious evaluator tampering.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

LETTERS = "ABCD"
FIVE_OPTION_LETTERS = "ABCDE"
STATUSES = {"valid_choice", "invalid_response", "timeout", "error", "interrupted"}
RESPONSE_PROTOCOL = "blind-independent-option-reason-v2"
FIVE_OPTION_RESPONSE_PROTOCOL = "blind-independent-five-option-reason-v1"
MAX_REASON_LENGTH = 400
HISTORY_RESPONSE_PROTOCOL = "history-gt-independent-option-reason-v1"
FIVE_OPTION_HISTORY_RESPONSE_PROTOCOL = "history-gt-independent-five-option-reason-v1"
RESPONSE_PROTOCOLS = {
    RESPONSE_PROTOCOL,
    FIVE_OPTION_RESPONSE_PROTOCOL,
    HISTORY_RESPONSE_PROTOCOL,
    FIVE_OPTION_HISTORY_RESPONSE_PROTOCOL,
}


def option_letters(option_count: int) -> str:
    """Return the supported labels for a four- or five-option question set."""
    if type(option_count) is not int or option_count not in {4, 5}:
        raise ValueError("option_count must be 4 or 5")
    return LETTERS if option_count == 4 else FIVE_OPTION_LETTERS


def question_option_count(questions: dict[str, Any]) -> int:
    """Return the shared option count after question validation."""
    return len(questions["items"][0]["options"])


def administration_protocol(
    test_mode: str, contexts_sha256: str | None, option_count: int = 4
) -> str:
    """Validate administration identity without loading any historical GT."""
    option_letters(option_count)
    if test_mode == "question_only" and contexts_sha256 is None:
        return RESPONSE_PROTOCOL if option_count == 4 else FIVE_OPTION_RESPONSE_PROTOCOL
    if (
        test_mode == "history_gt"
        and isinstance(contexts_sha256, str)
        and re.fullmatch(r"[0-9a-f]{64}", contexts_sha256)
    ):
        return (
            HISTORY_RESPONSE_PROTOCOL
            if option_count == 4
            else FIVE_OPTION_HISTORY_RESPONSE_PROTOCOL
        )
    raise ValueError("invalid test mode/context fingerprint combination")


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically persist an artifact, including partial blind answers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def fingerprint(value: Any) -> str:
    """Hash canonical JSON, preserving item and option order."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def turn_id(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("turn_id must be a positive integer")
    return value


def validate_questions(data: Any) -> dict[str, Any]:
    """Reject extra fields at every level instead of stripping potential keys."""
    if not isinstance(data, dict) or set(data) != {"items"}:
        raise ValueError("question file must contain only items")
    if not isinstance(data["items"], list) or not data["items"]:
        raise ValueError("question file needs at least one item")
    seen: set[int] = set()
    question_set_option_count = None
    for item in data["items"]:
        if not isinstance(item, dict) or set(item) != {"turn_id", "stem", "options"}:
            raise ValueError("question item must contain only turn_id, stem, options")
        tid = turn_id(item["turn_id"])
        if tid in seen:
            raise ValueError(f"duplicate turn_id {tid}")
        seen.add(tid)
        nonempty(item["stem"], "stem")
        options = item["options"]
        if not isinstance(options, list):
            raise ValueError(f"turn {tid}: options must be a list")
        labels = option_letters(len(options))
        if question_set_option_count is None:
            question_set_option_count = len(options)
        elif len(options) != question_set_option_count:
            raise ValueError("all questions in a set must have the same option count")
        texts = []
        for letter, option in zip(labels, options, strict=True):
            if not isinstance(option, dict) or set(option) != {"label", "text"}:
                raise ValueError("option must contain only label and text")
            if option["label"] != letter:
                raise ValueError(f"option labels must be {', '.join(labels)} in order")
            texts.append(nonempty(option["text"], "option text").strip().casefold())
        if len(set(texts)) != len(options):
            raise ValueError(f"turn {tid}: duplicate option texts")
    return data


def load_questions(path: Path) -> dict[str, Any]:
    return validate_questions(json.loads(path.read_text(encoding="utf-8")))


def validate_prospective_stem(stem: str) -> None:
    """Reject common retrospective/effect-lookup prompts; this is not clinical review."""
    nonempty(stem, "stem")
    question = stem[stem.rfind(". ") + 2 :] if ". " in stem else stem
    if re.search(
        r"\b(recorded|documented|same.turn|was taken|was administered|was ordered)\b",
        question,
        re.IGNORECASE,
    ):
        raise ValueError(
            "stem asks for a retrospective action; use a prospective decision task"
        )
    if "most appropriate" not in question.casefold():
        raise ValueError("stem must ask which action is most appropriate")
    if re.search(
        r"\b(which|what)\b.*\b(directly|provides|represents|matches)\b",
        question,
        re.IGNORECASE,
    ):
        raise ValueError(
            "stem may reveal the key's effect; rewrite the decision question"
        )


def export_questions(
    patient_id: str,
    records: list[dict[str, Any]],
    *,
    seed: int,
    option_count: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Freeze parallel display text and balanced positions; retain exact labels separately."""
    if not records:
        raise ValueError("no generated items to export")
    labels = option_letters(option_count)
    rng = random.Random(seed)
    positions = [index % option_count for index in range(len(records))]
    rng.shuffle(positions)
    questions, keys, reviews = [], [], []
    for record, position in zip(records, positions, strict=True):
        item = record["item"]
        tid = turn_id(record["turn_id"])
        validate_prospective_stem(item["stem"])
        key_text = nonempty(
            item.get("key_option_text"), "key_option_text (regenerate legacy items)"
        )
        others = [
            nonempty(row.get("action"), "distractor") for row in item["distractors"]
        ]
        if len(others) != option_count - 1:
            raise ValueError(f"expected {option_count - 1} distractors")
        rng.shuffle(others)
        others.insert(position, key_text)
        options = [
            {"label": letter, "text": text}
            for letter, text in zip(labels, others, strict=True)
        ]
        questions.append({"turn_id": tid, "stem": item["stem"], "options": options})
        keys.append(
            {
                "turn_id": tid,
                "correct_option": labels[position],
                "selected_gt_action_exact": item["selected_gt_action_exact"],
                "key_option_text": key_text,
            }
        )
        lengths = [len(text.split()) for text in others]
        flags = []
        if max(lengths) > 2 * min(lengths):
            flags.append("option_length_imbalance")
        if any(
            re.search(r"\b(records|total)\b|^(Started|Administered|Procedure:)", text)
            for text in others
        ):
            flags.append("chart_style_option_text")
        reviews.append(
            {
                "turn_id": tid,
                "surface_flags": flags,
                "review_status": record.get("export_review_status")
                or (record.get("audit") or {}).get("status", "not_audited"),
                "audit_matches_current_item": (
                    record.get("audit_item_sha256") == fingerprint(item)
                    if record.get("audit_item_sha256")
                    else None
                ),
                "manual_curation": record.get("manual_curation"),
            }
        )
    clean = validate_questions({"items": questions})
    sheet = {
        "schema": "mcq-answer-sheet-v1",
        "patient_id": str(patient_id),
        "questions_sha256": fingerprint(clean),
        "position_seed": seed,
        "scoring_basis": "exact retrospective-label agreement; not clinical accuracy",
        "clinical_review": "Not clinically adjudicated; surface flags do not certify item validity.",
        "items": keys,
        "item_reviews": reviews,
    }
    return clean, sheet


def answer_letter(raw: str, *, option_count: int = 4) -> str | None:
    """Accept single letters and legacy JSON, never extract letters from rationale prose."""
    labels = option_letters(option_count)
    match = re.fullmatch(
        rf"\s*(?:answer\s*[:=]\s*)?([{labels}])\s*[.!]?\s*", raw, re.IGNORECASE
    )
    if match:
        return match.group(1).upper()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    answer = data.get("answer") if isinstance(data, dict) else None
    return (
        answer
        if isinstance(answer, str) and len(answer) == 1 and answer in labels
        else None
    )


def option_reason(
    raw: str, *, option_count: int = 4
) -> tuple[str | None, str | None]:
    """Parse the public answer summary, never infer a choice from rationale prose."""
    labels = option_letters(option_count)
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(data, dict) or set(data) != {"answer", "brief_reason"}:
        return None, None
    answer, reason = data["answer"], data["brief_reason"]
    if (
        not isinstance(answer, str)
        or len(answer) != 1
        or answer not in labels
        or not isinstance(reason, str)
        or not reason.strip()
        or len(reason.strip()) > MAX_REASON_LENGTH
    ):
        return None, None
    return answer, reason.strip()


def validate_answers(
    data: dict[str, Any], questions: dict[str, Any], patient_id: str
) -> None:
    """Bind a resume/scoring artifact to the exact frozen questions and patient."""
    if data.get("questions_sha256") != fingerprint(questions):
        raise ValueError("answers fingerprint differs from frozen questions")
    if data.get("patient_id") != str(patient_id):
        raise ValueError("answers patient_id mismatch")
    mode = data.get("test_mode", "question_only")
    option_count = question_option_count(questions)
    labels = option_letters(option_count)
    protocol = administration_protocol(
        mode, data.get("contexts_sha256"), option_count
    )
    if mode == "history_gt" and data.get("protocol_version") != protocol:
        raise ValueError("history-GT answers require the history response protocol")
    if (
        mode == "question_only"
        and data.get("protocol_version")
        in {HISTORY_RESPONSE_PROTOCOL, FIVE_OPTION_HISTORY_RESPONSE_PROTOCOL}
    ):
        raise ValueError("history response protocol requires history_gt mode")
    if (
        mode == "question_only"
        and data.get("protocol_version") in RESPONSE_PROTOCOLS
        and data.get("protocol_version") != protocol
    ):
        raise ValueError("answer response protocol does not match question options")
    ids = {item["turn_id"] for item in questions["items"]}
    seen = set()
    if not isinstance(data.get("answers"), list):
        raise TypeError("answers must be a list")
    for row in data["answers"]:
        tid = turn_id(row["turn_id"])
        if tid not in ids or tid in seen:
            raise ValueError("duplicate or unknown answer turn_id")
        seen.add(tid)
        status, answer = row.get("response_status"), row.get("answer")
        if status not in STATUSES:
            raise ValueError("unknown response status")
        if status == "valid_choice":
            if not isinstance(answer, str) or len(answer) != 1 or answer not in labels:
                raise ValueError(
                    f"valid_choice requires exactly one {', '.join(labels)} answer"
                )
            if data.get("protocol_version") in RESPONSE_PROTOCOLS:
                parsed, _ = option_reason(
                    json.dumps(
                        {"answer": answer, "brief_reason": row.get("brief_reason")}
                    ),
                    option_count=option_count,
                )
                if parsed is None:
                    raise ValueError(
                        "valid_choice requires a brief_reason of 1-400 characters"
                    )
        elif answer is not None:
            raise ValueError("nonvalid response cannot contain a scored answer")
    omitted = data.get("omitted_turn_ids", [])
    if not isinstance(omitted, list):
        raise TypeError("omitted_turn_ids must be a list")
    for raw_tid in omitted:
        tid = turn_id(raw_tid)
        if tid not in ids or tid in seen:
            raise ValueError("duplicate or unknown omitted turn_id")
        seen.add(tid)


def collect_answers(
    questions: dict[str, Any],
    output: Path,
    *,
    patient_id: str,
    model: str,
    call: Callable[[dict[str, Any]], str],
    max_items: int | None = None,
    test_mode: str = "question_only",
    contexts_sha256: str | None = None,
    retry_statuses: set[str] | None = None,
) -> dict[str, Any]:
    """Collect blind responses without ever accepting cases, keys or correctness feedback.

    Every attempted item, including timeout/error/invalid/interrupted, is final for this run.
    An interrupted marker is saved before calling the provider, so a killed process
    does not silently submit the same item again when resumed.
    Resumption skips those attempts; use a new output path for an intentional retest.
    """
    validate_questions(questions)
    option_count = question_option_count(questions)
    labels = option_letters(option_count)
    protocol = administration_protocol(test_mode, contexts_sha256, option_count)
    if max_items is not None and max_items < 1:
        raise ValueError("max_items must be positive")
    if output.exists():
        data = json.loads(output.read_text(encoding="utf-8"))
        validate_answers(data, questions, patient_id)
        if (
            data.get("model") != model
            or data.get("protocol_version") != protocol
            or data.get("test_mode", "question_only") != test_mode
            or data.get("contexts_sha256") != contexts_sha256
        ):
            raise ValueError("resume model or protocol differs; use a new answer file")
    else:
        data = {
            "patient_id": str(patient_id),
            "model": model,
            "protocol_version": protocol,
            "test_mode": test_mode,
            "contexts_sha256": contexts_sha256,
            "response_format": {
                "answer": "|".join(labels),
                "brief_reason": "1-400 characters",
            },
            "protocol": (
                "Independent requests; patient context, earlier safe turns and GT, current safe turn, and frozen MCQ supplied; no current/future GT."
                if test_mode == "history_gt"
                else "Independent requests; only each question stem and its frozen options were supplied."
            ),
            "questions_sha256": fingerprint(questions),
            "answers": [],
        }
    retry_ids: set[int] = set()
    omitted_ids = set(data.get("omitted_turn_ids", []))
    if retry_statuses:
        retained_rows = []
        for row in data["answers"]:
            if row["turn_id"] in omitted_ids:
                continue
            row.pop("retry_history", None)
            if row["response_status"] in retry_statuses:
                if row.get("retry_count", 0) >= 1:
                    omitted_ids.add(row["turn_id"])
                    continue
                row["retry_count"] = 1
                row.update(
                    answer=None, brief_reason=None, response_status="interrupted"
                )
                retry_ids.add(row["turn_id"])
            elif (
                row.get("retry_count", 0) >= 1
                and row["response_status"] == "interrupted"
            ):
                # A prior retry was interrupted; do not risk submitting it repeatedly.
                omitted_ids.add(row["turn_id"])
                continue
            retained_rows.append(row)
        data["answers"] = retained_rows
        data["omitted_turn_ids"] = sorted(omitted_ids)
    done = {row["turn_id"] for row in data["answers"]} - retry_ids | omitted_ids
    rows_by_id = {row["turn_id"]: row for row in data["answers"]}

    def persist() -> None:
        data.update(
            {
                "num_items": len(questions["items"]),
                "num_attempted": len(data["answers"]),
                "num_omitted": len(data.get("omitted_turn_ids", [])),
                "num_valid_responses": sum(
                    r["response_status"] == "valid_choice" for r in data["answers"]
                ),
                "num_timeouts": sum(
                    r["response_status"] == "timeout" for r in data["answers"]
                ),
                "num_invalid_responses": sum(
                    r["response_status"] == "invalid_response" for r in data["answers"]
                ),
                "num_errors": sum(
                    r["response_status"] == "error" for r in data["answers"]
                ),
                "num_interrupted": sum(
                    r["response_status"] == "interrupted" for r in data["answers"]
                ),
                "complete": len(data["answers"]) + len(data.get("omitted_turn_ids", []))
                == len(questions["items"]),
            }
        )
        write_json(output, data)

    persist()
    if retry_statuses:
        pending_ids = retry_ids
    else:
        eligible = (
            questions["items"] if max_items is None else questions["items"][:max_items]
        )
        pending_ids = {
            item["turn_id"] for item in eligible if item["turn_id"] not in done
        }
    pending = [item for item in questions["items"] if item["turn_id"] in pending_ids]
    for item in pending:
        row = rows_by_id.get(item["turn_id"])
        if row is None:
            row = {
                "turn_id": item["turn_id"],
                "answer": None,
                "response_status": "interrupted",
                "brief_reason": None,
            }
            data["answers"].append(row)
            rows_by_id[item["turn_id"]] = row
        else:
            row.update(answer=None, brief_reason=None, response_status="interrupted")
        persist()
        try:
            answer, reason = option_reason(call(item), option_count=option_count)
            row.update(
                answer=answer,
                brief_reason=reason,
                response_status="valid_choice" if answer else "invalid_response",
            )
        except subprocess.TimeoutExpired:
            row["response_status"] = "timeout"
        except (RuntimeError, OSError):
            # Provider details are already streamed by the caller; never save credentials/thinking.
            row["response_status"] = "error"
        if row["response_status"] == "valid_choice":
            row.pop("retry_count", None)
        elif row["response_status"] == "error" and row.get("retry_count", 0) >= 1:
            data["answers"].remove(row)
            rows_by_id.pop(item["turn_id"], None)
            omitted_ids.add(item["turn_id"])
            data["omitted_turn_ids"] = sorted(omitted_ids)
        persist()
    return data


def score_answers(
    questions: dict[str, Any],
    sheet: dict[str, Any],
    answers: dict[str, Any],
    *,
    allow_partial: bool = False,
    test_mode: str | None = None,
    contexts_sha256: str | None = None,
) -> dict[str, Any]:
    """Score only after collection, rejecting changed tests and mismatched/duplicate IDs."""
    validate_questions(questions)
    labels = option_letters(question_option_count(questions))
    if sheet.get("schema") != "mcq-answer-sheet-v1" or sheet.get(
        "questions_sha256"
    ) != fingerprint(questions):
        raise ValueError("answer sheet does not match frozen questions")
    validate_answers(answers, questions, sheet["patient_id"])
    mode = answers.get("test_mode", "question_only")
    if test_mode is not None and test_mode != mode:
        raise ValueError("score test mode differs from collected answers")
    if mode == "history_gt":
        if (
            contexts_sha256 is None
            or answers.get("contexts_sha256") != contexts_sha256
            or sheet.get("contexts_sha256") != contexts_sha256
        ):
            raise ValueError(
                "score requires matching frozen context, answers and sheet fingerprints"
            )
    elif contexts_sha256 is not None:
        raise ValueError("question-only scoring cannot accept a context fingerprint")
    keys = {}
    for row in sheet["items"]:
        tid = turn_id(row["turn_id"])
        if tid in keys or row.get("correct_option") not in labels:
            raise ValueError("duplicate/invalid answer-sheet key")
        keys[tid] = row
    if set(keys) != {item["turn_id"] for item in questions["items"]}:
        raise ValueError("answer sheet turn IDs differ from questions")
    for item in questions["items"]:
        key = keys[item["turn_id"]]
        shown = {opt["label"]: opt["text"] for opt in item["options"]}
        if shown[key["correct_option"]] != key["key_option_text"]:
            raise ValueError("answer-sheet option mapping differs from questions")
    by_id = {row["turn_id"]: row for row in answers["answers"]}
    omitted_ids = set(answers.get("omitted_turn_ids", []))
    complete = len(by_id) + len(omitted_ids) == len(keys)
    if not complete and not allow_partial:
        raise ValueError(
            "collection incomplete; finish testing or explicitly use --allow-partial"
        )
    rows = []
    for item in questions["items"]:
        tid = item["turn_id"]
        if tid in omitted_ids:
            continue
        response = by_id.get(tid, {"answer": None, "response_status": "missing"})
        rows.append(
            {
                "turn_id": tid,
                **response,
                "correct_option": keys[tid]["correct_option"],
                "exact_match": response["answer"] == keys[tid]["correct_option"],
            }
        )
    hits = sum(row["exact_match"] for row in rows)
    valid = sum(row["response_status"] == "valid_choice" for row in rows)
    return {
        "schema": "mcq-score-v1",
        "patient_id": sheet["patient_id"],
        "model": answers["model"],
        "response_protocol": answers.get("protocol_version"),
        "test_mode": mode,
        "contexts_sha256": answers.get("contexts_sha256"),
        "reasoning_scored": False,
        "questions_sha256": fingerprint(questions),
        "complete": complete,
        "scoring_basis": "exact retrospective-label agreement; not clinical accuracy or decision quality",
        "num_items": len(rows),
        "num_frozen_items": len(keys),
        "num_omitted": len(omitted_ids),
        "num_attempted": len(by_id),
        "num_valid_responses": valid,
        "num_timeouts": sum(r["response_status"] == "timeout" for r in rows),
        "num_invalid_responses": sum(
            r["response_status"] == "invalid_response" for r in rows
        ),
        "num_errors": sum(r["response_status"] == "error" for r in rows),
        "num_interrupted": sum(r["response_status"] == "interrupted" for r in rows),
        "num_missing": len(keys) - len(by_id) - len(omitted_ids),
        "exact_matches": hits,
        "exact_label_agreement_all_items": hits / len(rows) if rows else None,
        "exact_label_agreement_valid_responses": hits / valid if valid else None,
        "item_reviews": [
            review
            for review in sheet.get("item_reviews", [])
            if review.get("turn_id") not in omitted_ids
        ],
        "omitted_turn_ids": sorted(omitted_ids),
        "items": rows,
    }
