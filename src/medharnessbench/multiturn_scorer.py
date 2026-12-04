"""Multiturn LLM-judge scorer for MedHarnessBench agent trajectories.

Grades an agent trajectory (``{"patient_id", "turns": [{"turn_id",
"agent_actions", "rationale"}]}``) against the event-driven benchmark
``benchmark/patient_<id>.json``.

Per turn the judge grades up to four checks:

- ``action_coverage``: every ground-truth action is covered by the agent's
  decision (drug + dose + route, transfer target, discharge destination).
- ``no_hallucinated_actions``: the agent starts no order that is absent from
  the ground truth and clinically inappropriate.
- ``continue_correctness``: when ground truth is ``Continue current
  management``, the agent starts no new substantive order.
- ``critical_response``: on critical turns, the agent's decision responds to
  the deterioration or abnormal finding in the decision point.

Checks that cannot apply to a turn are recorded as ``n/a`` without a judge
call. Trajectory-level aggregates: ``mean_fractional``,
``critical_fractional``, ``first_vs_last_half``, ``binary_reward`` and
``failed_actions``.

The judge client and verdict parsing are reused from
``medharnessbench.scorer`` (``MEDHARNESS_JUDGE_PROVIDER`` /
``MEDHARNESS_JUDGE_BASE_URL`` / ``MEDHARNESS_JUDGE_MODEL``, with
anthropic/openai support).

CLI::

    uv run python -m medharnessbench.multiturn_scorer \
        benchmark/patient_10006580.json --trajectory-file traj.json \
        [--out scorecard.json] [--model MODEL]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from medharnessbench import deterministic
from medharnessbench.normalizer import normalize_action
from medharnessbench.deterministic import (
    CONTINUE_ACTION,
    FULL_WEIGHT,
    PARTIAL_WEIGHT,
    evaluate_turn,
    validate_pair,
)
from medharnessbench.scorer import (
    DEFAULT_JUDGE_MODEL,
    JudgeClient,
    _build_client,
    _complete,
    _parse_verdict,
)

ACTION_COVERAGE = "action_coverage"
NO_HALLUCINATION = "no_hallucinated_actions"
CONTINUE_CORRECTNESS = "continue_correctness"
CRITICAL_RESPONSE = "critical_response"

_CHECK_NAMES = (
    ACTION_COVERAGE,
    NO_HALLUCINATION,
    CONTINUE_CORRECTNESS,
    CRITICAL_RESPONSE,
)

_CHECK_DESCRIPTIONS = {
    ACTION_COVERAGE: (
        "Every ground-truth action that actually happened in the interval "
        "after this turn is reflected in the agent's decision."
    ),
    NO_HALLUCINATION: (
        "The agent starts no order that is absent from the ground truth and "
        "clinically inappropriate for the patient state."
    ),
    CONTINUE_CORRECTNESS: (
        "When the ground truth is to continue current management, the agent "
        "starts no new substantive order."
    ),
    CRITICAL_RESPONSE: (
        "On a critical turn, the agent's decision responds to the "
        "deterioration or abnormal finding described in the decision point."
    ),
}

_CHECK_RUBRICS = {
    ACTION_COVERAGE: (
        "Grade every concrete ground-truth action against the agent's "
        "decision. For each ground-truth action assign one level: 'full' "
        "when matched with complete specification (a medication matches "
        "when drug name, dose and route all agree, minor wording or "
        "abbreviation differences acceptable; a transfer matches when the "
        "destination unit agrees; a discharge matches when the destination "
        "agrees); 'partial' when the agent identified the correct action "
        "(drug name matches) but omitted the dose or route; 'none' when "
        "not covered. The generic action 'Continue current management' "
        "never covers a concrete ground-truth action. Record one entry "
        "per concrete ground-truth action in 'coverage', as "
        '{"action": "<the ground-truth action>", "level": "full" | '
        '"partial" | "none"}. The score is computed from these levels '
        "automatically - do NOT compute it yourself. Set verdict to "
        "'pass' only when every level is 'full', otherwise 'fail'. List "
        "every ground-truth action scored below 'full' in 'actions'."
    ),
    NO_HALLUCINATION: (
        "Fail only if the agent started a substantively new order (new drug, "
        "dose or route; a new transfer; a new discharge decision) that "
        "appears in neither the ground-truth actions nor the patient's "
        "ongoing treatment, and starting it would be clinically "
        "inappropriate for this patient state. Continuing or re-ordering a "
        "medication the patient already receives is NOT a hallucination, and "
        "minor equivalent phrasings of a ground-truth action are NOT "
        "hallucinations. List the inappropriate agent actions in 'actions'."
    ),
    CONTINUE_CORRECTNESS: (
        "Applies only when the ground-truth actions are exactly ['Continue "
        "current management']. Fail if the agent started any substantively "
        "new therapeutic order (new medication or dose change, transfer "
        "request, or discharge decision) instead of continuing current "
        "management. Re-affirming existing treatment, routine monitoring, or "
        "re-checks of already-planned labs are acceptable. List the "
        "inappropriate new orders in 'actions'."
    ),
    CRITICAL_RESPONSE: (
        "Applies only on critical turns. Fail if the agent's decision "
        "ignores the specific deterioration, new abnormal lab, or status "
        "change highlighted in the decision point (for example no treatment "
        "change, no escalation, and no relevant workup while the patient is "
        "unstable). The response must be clinically appropriate for the "
        "finding, but it need not match the ground-truth actions exactly - "
        "that is the action_coverage check's job. List the unaddressed "
        "critical findings in 'actions'."
    ),
}

_NA_REASONS = {
    ACTION_COVERAGE: "no concrete ground-truth actions to cover this turn",
    CONTINUE_CORRECTNESS: (
        "ground truth contains concrete actions, not 'Continue current management'"
    ),
    CRITICAL_RESPONSE: "turn is not a critical turn",
}

_ACTION_EQUIVALENCE_PROMPT = """\
You are comparing two clinical action statements for semantic equivalence.
Judge whether the agent action expresses the same concrete clinical intent as
the ground-truth action. Ignore wording differences, but do not treat merely
related, broader, or clinically plausible actions as equivalent. Medication
name, dose, and route differences are material unless the text makes them
explicitly equivalent. A missing action is not equivalent. Return one JSON
object only: {{"equivalent": true|false, "reason": "brief explanation"}}.

Agent action: {agent_action}
Ground-truth action: {ground_truth_action}
"""

_JUDGE_PROMPT = """\
You are grading a clinical AI agent's decision at one turn of a multiturn
hospital-stay simulation.

## Patient and turn context
Patient {patient_id}, {age}, {sex}. Admitted {admit_time}
({admission_type}). Primary diagnosis: {primary_dx}
Turn {turn_id} at {timestamp}, {hours}h since admission. Turn type:
{turn_type}

## Decision point presented to the agent
{decision_point}

## Data available to the agent at this turn
{available_data}

## Ground-truth actions that actually happened right after this turn
{ground_truth_actions}

## Agent's decision at this turn
<agent_actions>
{agent_actions}
</agent_actions>
<agent_rationale>
{rationale}
</agent_rationale>

## Check to verify: {check_name}
{check_description}

## Grading rubric
{rubric}

Judge ONLY this check against the rubric, based solely on the context above.
Respond with a JSON object on a single line, no other text:
{{"verdict": "pass" | "fail" | "n/a", "reason": "<one or two sentences citing the agent's decision>", "actions": ["<specific missed ground-truth actions or inappropriate agent actions; empty list if none>"], "coverage": [{{"action": "<ground-truth action>", "level": "full" | "partial" | "none"}}]}}
Include "coverage" only for the action_coverage check (one entry per
concrete ground-truth action); omit it for every other check.
Use "n/a" only when the rubric cannot apply to this turn at all.\
"""


def load_benchmark(path: str | Path) -> dict[str, Any]:
    """Load and validate one ``benchmark/patient_<id>.json`` file.

    Args:
        path: Path to the benchmark JSON file.

    Returns:
        The parsed benchmark dict.

    Raises:
        ValueError: If required keys are missing.
    """
    bench = json.loads(Path(path).read_text())
    for key in ("patient_id", "turns"):
        if key not in bench:
            raise ValueError(f"benchmark missing {key!r}: {path}")
    return bench


def load_trajectory(path: str | Path) -> dict[str, Any]:
    """Load and validate an agent trajectory JSON file.

    Args:
        path: Path to the trajectory JSON.

    Returns:
        The parsed trajectory dict.

    Raises:
        ValueError: If the ``turns`` list is missing or malformed.
    """
    traj = json.loads(Path(path).read_text())
    turns = traj.get("turns")
    if not isinstance(turns, list):
        raise TypeError(f"trajectory must contain a 'turns' list: {path}")
    return traj


def _fmt_list(actions: list[str]) -> str:
    """Render an action list as bullets, or ``(none)`` when empty."""
    if not actions:
        return "(none)"
    return "\n".join(f"- {a}" for a in actions)


def _fmt_primary_dx(primary: dict[str, Any] | None) -> str:
    """Render the primary diagnosis as ``code description``."""
    if not primary:
        return "(unknown)"
    code = primary.get("code")
    desc = primary.get("description", "")
    return f"{code} {desc}".strip() if code else desc


def _turn_context(
    benchmark: dict[str, Any],
    turn: dict[str, Any],
    traj_turn: dict[str, Any],
) -> dict[str, str]:
    """Format the shared per-turn context block for the judge prompt."""
    demo = benchmark.get("demographics") or {}
    admission = benchmark.get("admission") or {}
    return {
        "patient_id": str(benchmark.get("patient_id")),
        "age": str(demo.get("age", "(unknown)")),
        "sex": str(demo.get("sex", "(unknown)")),
        "admit_time": str(benchmark.get("admit_time", "(unknown)")),
        "admission_type": str(admission.get("admission_type", "(unknown)")),
        "primary_dx": _fmt_primary_dx(benchmark.get("primary_diagnosis")),
        "turn_id": str(turn.get("turn_id")),
        "timestamp": str(turn.get("timestamp", "(unknown)")),
        "hours": str(turn.get("time_since_admit_hours")),
        "turn_type": str(turn.get("turn_type", "(unknown)")),
        "decision_point": str(turn.get("decision_point", "")),
        "available_data": json.dumps(
            turn.get("available_data") or {}, indent=2, ensure_ascii=False
        ),
        "ground_truth_actions": _fmt_list(turn.get("ground_truth_actions") or []),
        "agent_actions": _fmt_list(traj_turn.get("agent_actions") or []),
        "rationale": str(traj_turn.get("rationale") or "(not provided)"),
    }


def _applicable_checks(turn: dict[str, Any]) -> list[str]:
    """Return the check names that can apply to this turn."""
    gt = turn.get("ground_truth_actions") or []
    has_real_actions = any(a != CONTINUE_ACTION for a in gt)
    checks: list[str] = []
    if has_real_actions:
        checks.append(ACTION_COVERAGE)
    checks.append(NO_HALLUCINATION)
    if gt == [CONTINUE_ACTION]:
        checks.append(CONTINUE_CORRECTNESS)
    if turn.get("turn_type") == "critical":
        checks.append(CRITICAL_RESPONSE)
    return checks


def _coverage_score(verdict: dict[str, Any]) -> float:
    """Compute the weighted coverage score from per-action judge levels.

    Reads the ``coverage`` entries the judge was asked to produce (one
    ``{"action", "level"}`` pair per concrete ground-truth action) and
    weighs full matches 1.0 and partial (name-only) matches 0.5. Falls
    back to the binary verdict when the entries are missing or unusable:
    pass -> 1.0, fail -> 0.0.
    """
    entries = verdict.get("coverage")
    if isinstance(entries, list) and entries:
        weights = {"full": FULL_WEIGHT, "partial": PARTIAL_WEIGHT}
        scored = [weights.get(str(e.get("level", "")).lower(), 0.0) for e in entries]
        return sum(scored) / len(scored)
    return 1.0 if verdict["verdict"] == "pass" else 0.0


def _normalized_field_score(agent: dict[str, Any], expected: dict[str, Any]) -> float:
    """Score exact agreement on populated ground-truth fields.

    Dose values allow a 10% relative tolerance. Fields omitted from the
    ground-truth normalization are not part of that action's denominator.
    """
    fields = [
        key
        for key, value in expected.items()
        if value is not None and key != "rationale"
    ]
    if not fields:
        return 0.0
    matches = 0
    for field in fields:
        actual, target = agent.get(field), expected[field]
        if field == "dose":
            try:
                target_number = float(target)
                actual_number = float(actual)
                matched = abs(actual_number - target_number) <= abs(target_number) * 0.1
                if target_number == 0:
                    matched = actual_number == 0
            except (TypeError, ValueError):
                matched = False
        elif isinstance(actual, str) and isinstance(target, str):
            matched = actual.strip().casefold() == target.strip().casefold()
        else:
            matched = actual == target
        matches += int(matched)
    return matches / len(fields)


def _equivalence_judge(
    client: JudgeClient, model: str, agent_action: str, ground_truth_action: str
) -> tuple[float, str]:
    """Return a binary semantic-equivalence judgment for an action pair."""
    prompt = _ACTION_EQUIVALENCE_PROMPT.format(
        agent_action=agent_action, ground_truth_action=ground_truth_action
    )
    text = _complete(client, model, prompt)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"equivalence judge returned no JSON object: {text[:200]!r}")
    result = json.loads(text[start : end + 1])
    if not isinstance(result.get("equivalent"), bool):
        raise ValueError(f"invalid equivalence judgment: {result}")
    return float(result["equivalent"]), str(result.get("reason", ""))


def _hybrid_action_score(
    client: JudgeClient,
    model: str,
    agent_actions: list[str],
    ground_truth_actions: list[str],
) -> dict[str, Any]:
    """Match actions one-to-one and compute the requested 0.4/0.6 score."""
    normalized_agent = [normalize_action(action, client) for action in agent_actions]
    normalized_truth = [normalize_action(action, client) for action in ground_truth_actions]
    candidates: list[tuple[float, int, int]] = []
    for truth_index, truth in enumerate(normalized_truth):
        for agent_index, agent in enumerate(normalized_agent):
            candidates.append(
                (_normalized_field_score(agent, truth), truth_index, agent_index)
            )
    candidates.sort(reverse=True)

    used_truth: set[int] = set()
    used_agent: set[int] = set()
    pairs: list[dict[str, Any]] = []
    for normalized_score, truth_index, agent_index in candidates:
        if truth_index in used_truth or agent_index in used_agent:
            continue
        semantic_score, reason = _equivalence_judge(
            client, model, agent_actions[agent_index], ground_truth_actions[truth_index]
        )
        used_truth.add(truth_index)
        used_agent.add(agent_index)
        pairs.append(
            {
                "agent_action": agent_actions[agent_index],
                "ground_truth_action": ground_truth_actions[truth_index],
                "normalized_em_score": normalized_score,
                "llm_judge_score": semantic_score,
                "llm_judge_reason": reason,
                "final_score": 0.4 * normalized_score + 0.6 * semantic_score,
            }
        )

    denominator = max(len(agent_actions), len(ground_truth_actions))
    normalized_score = (
        sum(pair["normalized_em_score"] for pair in pairs) / denominator
        if denominator
        else 1.0
    )
    semantic_score = (
        sum(pair["llm_judge_score"] for pair in pairs) / denominator
        if denominator
        else 1.0
    )
    final_score = 0.4 * normalized_score + 0.6 * semantic_score
    return {
        "normalized_em_score": normalized_score,
        "llm_judge_score": semantic_score,
        "final_score": final_score,
        "action_pairs": pairs,
        "unmatched_agent_actions": [
            action for index, action in enumerate(agent_actions) if index not in used_agent
        ],
        "unmatched_ground_truth_actions": [
            action
            for index, action in enumerate(ground_truth_actions)
            if index not in used_truth
        ],
    }


def _judge_turn(
    client: JudgeClient,
    model: str,
    benchmark: dict[str, Any],
    turn: dict[str, Any],
    traj_turn: dict[str, Any],
) -> list[dict[str, Any]]:
    """Judge every applicable check for one turn.

    Returns:
        One result dict per check (all four, in canonical order), each with
        ``name``, ``verdict`` (pass/fail/n/a), ``reason``, ``actions`` and
        a ``score`` in [0, 1] (action_coverage carries the weighted
        full/partial coverage score; other checks are binary 1.0/0.0;
        n/a checks carry no score).
    """
    context = _turn_context(benchmark, turn, traj_turn)
    applicable = _applicable_checks(turn)
    results: list[dict[str, Any]] = []
    for name in applicable:
        prompt = _JUDGE_PROMPT.format(
            check_name=name,
            check_description=_CHECK_DESCRIPTIONS[name],
            rubric=_CHECK_RUBRICS[name],
            **context,
        )
        verdict = _parse_verdict(_complete(client, model, prompt))
        raw_actions = verdict.get("actions")
        actions = [str(a) for a in raw_actions] if isinstance(raw_actions, list) else []
        result = {
            "name": name,
            "verdict": verdict["verdict"],
            "reason": verdict.get("reason", ""),
            "actions": actions,
        }
        if name == ACTION_COVERAGE:
            result["score"] = _coverage_score(verdict)
        results.append(result)
    # Append non-applicable checks as n/a, then restore canonical order.
    for name in _CHECK_NAMES:
        if name not in applicable:
            results.append(
                {
                    "name": name,
                    "verdict": "n/a",
                    "reason": _NA_REASONS.get(name, "not applicable to this turn"),
                    "actions": [],
                }
            )
    order = {name: i for i, name in enumerate(_CHECK_NAMES)}
    results.sort(key=lambda r: order[r["name"]])
    return results


def _mean(values: list[float]) -> float:
    """Arithmetic mean of a non-empty list."""
    return sum(values) / len(values)


def score_trajectory(
    benchmark: dict[str, Any],
    trajectory: dict[str, Any],
    *,
    model: str | None = None,
    client: JudgeClient | None = None,
) -> dict[str, Any]:
    """Score a full agent trajectory against a benchmark patient.

    Args:
        benchmark: Parsed ``benchmark/patient_<id>.json`` dict.
        trajectory: Parsed trajectory dict with one entry per benchmark turn.
        model: Judge model; defaults to ``MEDHARNESS_JUDGE_MODEL`` or
            ``DEFAULT_JUDGE_MODEL``.
        client: Judge client; built from ``MEDHARNESS_JUDGE_PROVIDER`` when
            omitted.

    Returns:
        Scorecard dict with per-turn normalized EM, semantic judge, hybrid
        final scores, legacy qualitative check details, deterministic
        diagnostics, aggregate rewards, and ``failed_actions``.

    Raises:
        ValueError: If patient ids disagree or a benchmark turn has no
            matching trajectory turn.
    """
    traj_by_id = validate_pair(benchmark, trajectory)

    judge_model = model or os.environ.get("MEDHARNESS_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    judge_client = client or _build_client()

    turn_scores: list[dict[str, Any]] = []
    failed_actions: list[dict[str, Any]] = []
    for turn in benchmark["turns"]:
        traj_turn = traj_by_id[turn["turn_id"]]
        agent_actions = traj_turn.get("agent_actions") or []
        ground_truth_actions = turn.get("ground_truth_actions") or []
        hybrid = _hybrid_action_score(
            judge_client, judge_model, agent_actions, ground_truth_actions
        )
        checks = _judge_turn(judge_client, judge_model, benchmark, turn, traj_turn)
        det = evaluate_turn(
            turn,
            agent_actions,
            action_statuses=[
                str(action.get("status", ""))
                for action in (traj_turn.get("structured_actions") or [])
                if isinstance(action, dict)
            ],
        )
        applicable = [c for c in checks if c["verdict"] != "n/a"]
        passed = [c for c in applicable if c["verdict"] == "pass"]
        fractional = hybrid["final_score"]
        binary = 1.0 if fractional > 0.8 else 0.0
        turn_scores.append(
            {
                "turn_id": turn["turn_id"],
                "turn_type": turn.get("turn_type"),
                "binary_reward": binary,
                "fractional_reward": fractional,
                "normalized_em_score": hybrid["normalized_em_score"],
                "llm_judge_score": hybrid["llm_judge_score"],
                "final_score": hybrid["final_score"],
                "action_pairs": hybrid["action_pairs"],
                "unmatched_agent_actions": hybrid["unmatched_agent_actions"],
                "unmatched_ground_truth_actions": hybrid[
                    "unmatched_ground_truth_actions"
                ],
                "passed_checks": len(passed),
                "total_applicable_checks": len(applicable),
                "checks": checks,
                "deterministic": det,
            }
        )
        imperfect_pairs = [
            pair for pair in hybrid["action_pairs"] if pair["final_score"] < 1.0
        ]
        if (
            hybrid["unmatched_agent_actions"]
            or hybrid["unmatched_ground_truth_actions"]
            or imperfect_pairs
        ):
            failed_actions.append(
                {
                    "turn_id": turn["turn_id"],
                    "turn_type": turn.get("turn_type"),
                    "check": "hybrid_action_score",
                    "actions": hybrid["unmatched_agent_actions"]
                    + hybrid["unmatched_ground_truth_actions"]
                    + [
                        pair["agent_action"]
                        for pair in imperfect_pairs
                    ]
                    + [
                        pair["ground_truth_action"]
                        for pair in imperfect_pairs
                    ],
                    "reason": (
                        f"Normalized EM={hybrid['normalized_em_score']:.3f}; "
                        f"LLM judge={hybrid['llm_judge_score']:.3f}; "
                        f"final={hybrid['final_score']:.3f} (binary threshold > 0.8)."
                    ),
                }
            )
        for check in checks:
            if check["verdict"] == "fail":
                failed_actions.append(
                    {
                        "turn_id": turn["turn_id"],
                        "turn_type": turn.get("turn_type"),
                        "check": check["name"],
                        "actions": check["actions"],
                        "reason": check["reason"],
                    }
                )

    fracs = [ts["fractional_reward"] for ts in turn_scores]
    n = len(fracs)
    if n >= 2:
        mid = n // 2
        first_half = _mean(fracs[:mid])
        last_half = _mean(fracs[mid:])
    else:
        first_half = last_half = fracs[0] if fracs else 0.0

    critical_fracs = [
        ts["fractional_reward"] for ts in turn_scores if ts["turn_type"] == "critical"
    ]
    det_rewards = [ts["deterministic"]["deterministic_reward"] for ts in turn_scores]

    return {
        "patient_id": benchmark.get("patient_id"),
        "judge_model": judge_model,
        "num_turns": n,
        "turn_scores": turn_scores,
        "mean_fractional": _mean(fracs) if fracs else 0.0,
        "critical_fractional": _mean(critical_fracs) if critical_fracs else None,
        "first_vs_last_half": {
            "first_half": first_half,
            "last_half": last_half,
            "delta": last_half - first_half,
        },
        "binary_reward": 1.0 if turn_scores and _mean(fracs) > 0.8 else 0.0,
        "deterministic_reward": _mean(det_rewards) if det_rewards else 0.0,
        "failed_actions": failed_actions,
    }


def main() -> None:
    """CLI entry: score one trajectory against one benchmark patient."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", help="Path to benchmark/patient_<id>.json")
    parser.add_argument(
        "--trajectory-file",
        required=True,
        help="Path to the agent's trajectory.json",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "Output path for the scorecard JSON "
            "(default: <benchmark_dir>/scorecard_<patient_id>.json)"
        ),
    )
    parser.add_argument("--model", default=None, help="Judge model override")
    parser.add_argument(
        "--deterministic-only",
        action="store_true",
        help=(
            "Skip the LLM judge and score only with the deterministic "
            "quantitative checks (no API calls)"
        ),
    )
    args = parser.parse_args()

    benchmark = load_benchmark(args.benchmark)
    trajectory = load_trajectory(args.trajectory_file)

    if args.deterministic_only:
        scorecard = deterministic.evaluate_trajectory(benchmark, trajectory)
    else:
        scorecard = score_trajectory(benchmark, trajectory, model=args.model)

    out_path = (
        Path(args.out)
        if args.out
        else Path(args.benchmark).parent / f"scorecard_{scorecard['patient_id']}.json"
    )
    out_path.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out_path}")
    if args.deterministic_only:
        print(
            f"deterministic={scorecard['deterministic_reward']:.2f} "
            f"failed_actions={len(scorecard['failed_actions'])}"
        )
    else:
        print(
            f"binary={scorecard['binary_reward']} "
            f"mean_fractional={scorecard['mean_fractional']:.2f} "
            f"failed_actions={len(scorecard['failed_actions'])}"
        )


if __name__ == "__main__":
    main()
