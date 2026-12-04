"""LLM-judge scorer for MedHarnessBench tasks.

Reads a task directory (``task.json`` + ``expectations.json``) and an agent's
final answer, asks an LLM to judge each expectation check as pass/fail, and
writes a ``scorecard.json`` with two reward axes:

- ``binary_reward``: 1.0 only when every non-N/A check passes.
- ``fractional_reward``: passed_checks / total_checks (partial credit).

Judge backend is selected with ``MEDHARNESS_JUDGE_PROVIDER``:

- ``anthropic`` (default): Anthropic API; model defaults to a Claude Sonnet
  model; requires ``ANTHROPIC_API_KEY``.
- ``openai``: any OpenAI-compatible endpoint (e.g. vLLM); set
  ``MEDHARNESS_JUDGE_BASE_URL`` (e.g. ``http://host:8000/v1``) and
  ``MEDHARNESS_JUDGE_MODEL`` to the served model name. ``OPENAI_API_KEY``
  is forwarded when set.

``MEDHARNESS_JUDGE_MODEL`` overrides the model for either provider.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
import openai

DEFAULT_JUDGE_MODEL = "claude-sonnet-4-5"
JudgeClient = anthropic.Anthropic | openai.OpenAI

_JUDGE_PROMPT = """\
You are grading a clinical AI agent's answer against one expectation check.

## Task given to the agent
{instruction}

## Agent's answer
<answer>
{answer}
</answer>

## Check to verify: {check_name}
{check_description}

## Grading rubric
{rubric}

Judge ONLY this check against the rubric, based solely on the answer text.
Respond with a JSON object on a single line, no other text:
{{"verdict": "pass" | "fail" | "n/a", "reason": "<one or two sentences citing the answer>"}}
Use "n/a" only when the rubric cannot apply to this answer at all.\
"""


@dataclass
class TaskSpec:
    """A loaded task directory.

    Attributes:
        task_id: Unique task identifier (directory name).
        subject_id: MIMIC-IV subject the task concerns.
        instruction: Natural-language prompt shown to the agent.
        max_answer_chars: Cap applied to the answer before judging.
        checks: Expectation checks, each with name/description/rubric.
    """

    task_id: str
    subject_id: str
    instruction: str
    max_answer_chars: int | None
    checks: list[dict[str, str]]


def load_task(task_dir: str | Path) -> TaskSpec:
    """Load ``task.json`` and ``expectations.json`` from a task directory.

    Args:
        task_dir: Path to ``tasks/<task_id>/``.

    Returns:
        The parsed ``TaskSpec``.

    Raises:
        FileNotFoundError: If either file is missing.
        ValueError: If the task_ids disagree or checks are malformed.
    """
    task_dir = Path(task_dir)
    task = json.loads((task_dir / "task.json").read_text())
    expectations = json.loads((task_dir / "expectations.json").read_text())
    if task["task_id"] != expectations["task_id"]:
        raise ValueError(
            f"task_id mismatch: {task['task_id']} vs {expectations['task_id']}"
        )
    if task["task_id"] != task_dir.name:
        raise ValueError(
            f"task_id {task['task_id']} does not match directory {task_dir.name}"
        )
    checks = expectations["checks"]
    for check in checks:
        for field in ("name", "description", "rubric"):
            if field not in check:
                raise ValueError(f"check missing {field!r}: {check}")
    return TaskSpec(
        task_id=task["task_id"],
        subject_id=task["subject_id"],
        instruction=task["instruction"],
        max_answer_chars=task.get("max_answer_chars"),
        checks=checks,
    )


def _parse_verdict(text: str) -> dict[str, str]:
    """Extract the judge's JSON verdict from its raw response text."""
    # Thinking models may wrap the answer in a <think> block; drop it so
    # its braces cannot confuse the JSON extraction below.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"judge returned no JSON object: {text[:200]!r}")
    verdict = json.loads(text[start : end + 1])
    if verdict.get("verdict") not in ("pass", "fail", "n/a"):
        raise ValueError(f"invalid verdict: {verdict}")
    return verdict


def _build_client() -> JudgeClient:
    """Create a judge client from ``MEDHARNESS_JUDGE_PROVIDER``.

    Returns:
        An Anthropic client by default, or an OpenAI-compatible client
        pointed at ``MEDHARNESS_JUDGE_BASE_URL`` when the provider is
        ``openai``.

    Raises:
        ValueError: If the provider is unknown, or ``openai`` is selected
            without ``MEDHARNESS_JUDGE_BASE_URL``.
    """
    provider = os.environ.get("MEDHARNESS_JUDGE_PROVIDER", "anthropic")
    if provider == "anthropic":
        return anthropic.Anthropic()
    if provider == "openai":
        base_url = os.environ.get("MEDHARNESS_JUDGE_BASE_URL")
        if not base_url:
            raise ValueError(
                "MEDHARNESS_JUDGE_PROVIDER=openai requires MEDHARNESS_JUDGE_BASE_URL"
            )
        # vLLM and most local servers accept any non-empty API key.
        return openai.OpenAI(
            base_url=base_url,
            api_key=os.environ.get("OPENAI_API_KEY", "unused"),
        )
    raise ValueError(f"unknown MEDHARNESS_JUDGE_PROVIDER: {provider}")


def _complete(client: JudgeClient, model: str, prompt: str) -> str:
    """Return the judge's raw text for one prompt on either client type."""
    if isinstance(client, anthropic.Anthropic):
        response = client.messages.create(
            model=model,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")
    if isinstance(client, openai.OpenAI):
        response = client.chat.completions.create(
            model=model,
            # Thinking models spend 1-2k tokens reasoning before emitting
            # the verdict JSON; a small cap leaves content empty.
            max_tokens=4096,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""
    # Test doubles (mocks) follow the Anthropic-shaped path.
    response = client.messages.create(
        model=model,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def judge_check(
    client: JudgeClient,
    model: str,
    spec: TaskSpec,
    check: dict[str, str],
    answer: str,
) -> dict[str, str]:
    """Judge one expectation check against the agent answer.

    Args:
        client: Anthropic or OpenAI-compatible API client.
        model: Judge model identifier.
        spec: The task being graded.
        check: One expectation check (name/description/rubric).
        answer: The agent's final answer text.

    Returns:
        Dict with ``name``, ``verdict`` (pass/fail/n/a), and ``reason``.
    """
    prompt = _JUDGE_PROMPT.format(
        instruction=spec.instruction,
        answer=answer,
        check_name=check["name"],
        check_description=check["description"],
        rubric=check["rubric"],
    )
    verdict = _parse_verdict(_complete(client, model, prompt))
    return {
        "name": check["name"],
        "verdict": verdict["verdict"],
        "reason": verdict.get("reason", ""),
    }


def score_answer(
    task_dir: str | Path,
    answer: str,
    *,
    model: str | None = None,
    client: JudgeClient | None = None,
) -> dict[str, Any]:
    """Score an agent answer against every check of a task.

    Args:
        task_dir: Path to ``tasks/<task_id>/``.
        answer: The agent's final answer text.
        model: Judge model; defaults to ``MEDHARNESS_JUDGE_MODEL`` or
            ``DEFAULT_JUDGE_MODEL``.
        client: Judge client; built from ``MEDHARNESS_JUDGE_PROVIDER``
            when omitted.

    Returns:
        Scorecard dict with ``binary_reward``, ``fractional_reward``,
        per-check verdicts, and metadata.
    """
    spec = load_task(task_dir)
    if spec.max_answer_chars is not None:
        answer = answer[: spec.max_answer_chars]
    judge_model = model or os.environ.get("MEDHARNESS_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    judge_client = client or _build_client()

    verdicts = [
        judge_check(judge_client, judge_model, spec, check, answer)
        for check in spec.checks
    ]
    applicable = [v for v in verdicts if v["verdict"] != "n/a"]
    passed = [v for v in applicable if v["verdict"] == "pass"]
    binary = 1.0 if applicable and len(passed) == len(applicable) else 0.0
    fractional = len(passed) / len(applicable) if applicable else 0.0
    return {
        "task_id": spec.task_id,
        "judge_model": judge_model,
        "binary_reward": binary,
        "fractional_reward": fractional,
        "passed_checks": len(passed),
        "total_checks": len(spec.checks),
        "failed_checks": [v["name"] for v in applicable if v["verdict"] == "fail"],
        "checks": verdicts,
    }


def main() -> None:
    """CLI entry: score one answer file against one task directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_dir", help="Path to tasks/<task_id>/")
    parser.add_argument(
        "--answer-file",
        required=True,
        help="Text file containing the agent's final answer",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output path for scorecard.json (default: <task_dir>/scorecard.json)",
    )
    parser.add_argument("--model", default=None, help="Judge model override")
    args = parser.parse_args()

    answer = Path(args.answer_file).read_text()
    scorecard = score_answer(args.task_dir, answer, model=args.model)
    out_path = Path(args.out) if args.out else Path(args.task_dir) / "scorecard.json"
    out_path.write_text(json.dumps(scorecard, indent=2) + "\n")
    print(f"wrote {out_path}")
    print(
        f"binary={scorecard['binary_reward']} "
        f"fractional={scorecard['fractional_reward']:.2f} "
        f"failed={scorecard['failed_checks']}"
    )


if __name__ == "__main__":
    main()
