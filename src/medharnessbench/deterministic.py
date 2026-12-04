"""Deterministic (LLM-free) checks for quantitative ground truth.

Matches agent actions against ground-truth actions by normalized strings
and structured fields: drug + dose + route for medications, transfer
target units, discharge destinations, and procedure names. These checks
are fully reproducible and need no judge API call.

Qualitative judgments (clinical appropriateness of unplanned orders,
critical-response semantics) are NOT decided here; they stay with the
LLM judge in :mod:`medharnessbench.multiturn_scorer`, which embeds the
per-turn deterministic results in its scorecard.

Ground-truth action formats handled (one per benchmark turn window):

- ``Started <drug> <dose> <unit>, <route>``
- ``Administered <drug> (total <amount> <unit>, <n> records)``
- ``Procedure: <name>``
- ``Transferred to <unit>``
- ``Discharged to <destination>``
- ``Continue current management``
"""

from __future__ import annotations

import re
from typing import Any

CONTINUE_ACTION = "Continue current management"
_CONTINUE_NORM = "continue current management"

_MED_VERBS = ("administered ", "started ", "given ", "ordered ", "resumed ")

_TAIL_DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([a-z%]+)$")
_TOTAL_RE = re.compile(r"total (\d+(?:\.\d+)?)\s*([a-z%]+)")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_DOSE_RE = re.compile(
    r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*(units?|mg|mcg|ug|g|gm|grams?|ml|meq|mmol|doses?|%)\b",
    re.IGNORECASE,
)
_MED_ACTION_WORDS = {
    "administer", "administered", "give", "gave", "start", "started",
    "initiate", "initiated", "order", "ordered", "resume", "resumed",
    "restart", "restarted", "replace", "replaced", "replete", "repleted",
    "treat", "treated", "manage", "managed", "use", "used", "provide",
    "put", "keep", "continue", "continued",
    "provided", "increase", "decrease", "adjust", "adjusted", "hold", "held",
}
_MED_ACTION_PHRASES = ("put on", "keep on", "continue", "continue with")
_TRANSFER_WORDS = {"transfer", "transferred", "move", "moved", "send", "sent"}
_DISCHARGE_WORDS = {"discharge", "discharged", "send", "sent", "release", "released"}
_PROCEDURE_WORDS = {
    "perform", "performed", "place", "placed", "insert", "inserted",
    "order", "ordered", "undergo", "underwent", "complete", "completed",
}
FULL_WEIGHT = 1.0
PARTIAL_WEIGHT = 0.5
SCORING_SCHEMA_VERSION = "recorded-action-categories-v2"

_GENERIC_NAME_WORDS = {
    "administered", "started", "start", "total", "records", "record",
    "unit", "units", "dose", "ml", "mg", "mcg", "ug", "g", "gm",
    "gram", "grams", "meq", "mmol", "dose", "doses", "bag", "bags", "iv", "im", "sc",
    "po", "ng", "pr", "route", "immediate", "release", "prophylaxis",
}


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace."""
    return " ".join(text.lower().split())


def _numbers(text: str) -> list[float]:
    """Extract every numeric token from a string."""
    return [float(m) for m in _NUMBER_RE.findall(text)]


def parse_action(action: str) -> dict[str, Any]:
    """Parse one action string into its structured form.

    Returns:
        Dict with ``kind`` (continue/transfer/discharge/procedure/
        medication/other), ``name`` (normalized subject of the action),
        and optional ``dose``, ``unit``, ``route``.
    """
    norm = normalize(action)
    if norm == _CONTINUE_NORM:
        return {"kind": "continue", "name": ""}
    for prefix, kind in (
        ("transferred to ", "transfer"),
        ("discharged to ", "discharge"),
    ):
        if norm.startswith(prefix):
            return {"kind": kind, "name": norm[len(prefix) :]}
    if norm == "discharge action":
        # Agent-facing template form: bare discharge decision.
        return {"kind": "discharge", "name": ""}
    if norm.startswith("procedure:"):
        return {"kind": "procedure", "name": norm[len("procedure:") :].strip()}
    for verb in _MED_VERBS:
        if norm.startswith(verb):
            body = norm[len(verb) :]
            dose = unit = route = None
            if verb == "administered ":
                match = _TOTAL_RE.search(body)
                if match:
                    dose, unit = float(match.group(1)), match.group(2)
                body = re.split(r"\s*\(", body)[0].strip()
            else:
                if "," in body:
                    body, route = body.rsplit(",", 1)
                    route = route.strip()
                stripped = body.strip()
                tail = _TAIL_DOSE_RE.search(stripped)
                if tail:
                    dose, unit = float(tail.group(1)), tail.group(2)
                    body = stripped[: tail.start()].strip()
            return {
                "kind": "medication",
                "name": body.strip(),
                "dose": dose,
                "unit": unit,
                "route": route,
            }
    if norm.endswith(" started"):
        # Agent-facing template form: "<Medication> started" (no dose).
        return {
            "kind": "medication",
            "name": norm[: -len(" started")].strip(),
            "dose": None,
            "unit": None,
            "route": None,
        }
    return {"kind": "other", "name": norm, "dose": None, "unit": None, "route": None}


def _names_match(a: str, b: str) -> bool:
    """Case-insensitive containment match between two item names."""
    return bool(a) and bool(b) and (a in b or b in a)


def _keywords(text: str) -> set[str]:
    """Return meaningful lowercase tokens for entity-keyword matching."""
    return {
        token
        for token in _WORD_RE.findall(text.lower())
        if token not in _GENERIC_NAME_WORDS and not token.isdigit()
    }


def _near_entity_words(text: str, entity_keywords: set[str], radius: int = 8) -> list[str]:
    """Return the sentence tokens near a matching entity keyword."""
    words = _WORD_RE.findall(text.lower())
    positions = [i for i, word in enumerate(words) if word in entity_keywords]
    if not positions:
        return []
    selected = {
        i
        for pos in positions
        for i in range(max(0, pos - radius), min(len(words), pos + radius + 1))
    }
    return [words[i] for i in sorted(selected)]


def _has_positive_intent(text: str, entity_keywords: set[str], verbs: set[str]) -> bool:
    """Require a relevant verb near the entity without local negation."""
    words = _WORD_RE.findall(text.lower())
    entity_positions = [i for i, word in enumerate(words) if word in entity_keywords]
    negations = {"not", "never", "avoid", "without", "withhold", "withheld", "no"}
    for entity in entity_positions:
        for i in range(max(0, entity - 8), min(len(words), entity + 9)):
            if words[i] not in verbs:
                continue
            between = words[min(i, entity) : max(i, entity) + 1]
            before_verb = words[max(0, i - 3) : i]
            if not (negations & set(between + before_verb)):
                return True
    return False


def _explicit_dose(text: str, entity_keywords: set[str]) -> tuple[float, str] | None:
    """Extract a dose only when its amount is close to a drug-name keyword."""
    words = _WORD_RE.findall(text.lower())
    positions = [i for i, word in enumerate(words) if word in entity_keywords]
    for match in _DOSE_RE.finditer(text.lower()):
        before = _WORD_RE.findall(text.lower()[: match.start()])
        dose_index = len(before)
        if any(abs(dose_index - pos) <= 8 for pos in positions):
            amount = float(match.group(1))
            unit = match.group(2).lower().rstrip("s")
            if unit in {"gm", "gram"}:
                unit = "g"
            if unit == "ug":
                unit = "mcg"
            return amount, unit
    return None


def _explicit_route(text: str, entity_keywords: set[str]) -> str | None:
    """Extract an explicit route close to a medication keyword."""
    words = _WORD_RE.findall(text.lower())
    positions = [i for i, word in enumerate(words) if word in entity_keywords]
    aliases = {
        "po": "po", "oral": "po", "iv": "iv", "intravenous": "iv",
        "im": "im", "intramuscular": "im", "sc": "sc", "subcutaneous": "sc",
        "subcutaneously": "sc",
        "pr": "pr", "rectal": "pr", "ng": "ng",
    }
    routes = [(i, aliases[word]) for i, word in enumerate(words) if word in aliases]
    nearby = [route for i, route in routes if any(abs(i - pos) <= 8 for pos in positions)]
    return nearby[0] if nearby else None


def _keyword_match_level(agent_action: str, gt_action: str) -> str:
    """Match a free-form action by action intent and ground-truth keywords.

    Entity mentions alone do not match. The action must use a relevant verb
    near a ground-truth noun; medication matches are partial unless the text
    explicitly supplies all ground-truth dose/route details.
    """
    gt = parse_action(gt_action)
    if gt["kind"] == "continue":
        return "none"
    name_keywords = _keywords(gt["name"])
    if not name_keywords:
        return "none"
    sentence_words = _WORD_RE.findall(agent_action.lower())
    shared = name_keywords & set(sentence_words)
    if not shared:
        return "none"
    nearby = _near_entity_words(agent_action, shared)

    if gt["kind"] == "medication":
        has_intent = _has_positive_intent(
            agent_action, shared, _MED_ACTION_WORDS
        ) or any(
            phrase in normalize(agent_action)
            and _has_positive_intent(agent_action, shared, {phrase.split()[-1]})
            for phrase in _MED_ACTION_PHRASES
        )
        if not has_intent:
            return "none"
        dose = _explicit_dose(agent_action, shared)
        route = _explicit_route(agent_action, shared)
        if dose and gt["dose"] is not None:
            expected_unit = gt["unit"] or ""
            unit_aliases = {"gm": "g", "gram": "g", "grams": "g", "unit": "unit", "units": "unit"}
            actual_unit = unit_aliases.get(dose[1], dose[1])
            expected_unit = unit_aliases.get(expected_unit.lower(), expected_unit.lower())
            if dose[0] != gt["dose"] or actual_unit != expected_unit:
                return "none"
        if route and gt["route"]:
            expected_routes = {part.strip().lower() for part in gt["route"].replace("/", " ").split()}
            if route not in expected_routes:
                return "none"
        dose_complete = gt["dose"] is None or dose is not None
        route_complete = gt["route"] is None or route is not None
        return "full" if dose_complete and route_complete else "partial"

    if gt["kind"] == "transfer":
        return "full" if any(word in _TRANSFER_WORDS for word in nearby) else "none"
    if gt["kind"] == "discharge":
        destination = gt["name"]
        destination_words = _keywords(destination)
        if not destination_words.intersection(sentence_words):
            return "none"
        return "full" if any(word in _DISCHARGE_WORDS for word in nearby) else "none"
    if gt["kind"] == "procedure":
        return "full" if any(word in _PROCEDURE_WORDS for word in nearby) else "none"
    return "none"


def match_level(agent_action: str, gt_action: str) -> str:
    """Return full, partial, or none for one agent/ground-truth action pair."""
    agent = parse_action(agent_action)
    gt = parse_action(gt_action)
    if gt["kind"] == "continue" or agent["kind"] == "continue":
        return "none"
    if agent["kind"] != gt["kind"]:
        return _keyword_match_level(agent_action, gt_action) if agent["kind"] == "other" else "none"
    if normalize(agent_action) == normalize(gt_action):
        return "full"
    if agent["kind"] in {"transfer", "discharge", "procedure"}:
        if agent["kind"] == "discharge" and not agent["name"]:
            return "full"
        if _names_match(agent["name"], gt["name"]):
            return "full"
        return _keyword_match_level(agent_action, gt_action)
    if agent["kind"] == "medication":
        if not _names_match(agent["name"], gt["name"]):
            return _keyword_match_level(agent_action, gt_action)
        if agent["route"] is not None and gt["route"] is not None and agent["route"] != gt["route"]:
            return "none"
        both_dosed = agent["dose"] is not None and gt["dose"] is not None and agent["unit"] is not None and gt["unit"] is not None
        if both_dosed and (agent["dose"], agent["unit"]) != (gt["dose"], gt["unit"]):
            return "none"
        complete = (gt["dose"] is None or agent["dose"] is not None) and (gt["route"] is None or agent["route"] is not None)
        return "full" if complete else "partial"
    return "none"


def actions_match(agent_action: str, gt_action: str) -> bool:
    """Return whether keyword/structured matching covers one GT action."""
    return match_level(agent_action, gt_action) != "none"


def coverage(agent_actions: list[str], gt_actions: list[str]) -> dict[str, Any]:
    """Compute which ground-truth actions the agent's decision covers.

    Returns:
        Dict with ``covered`` (full), ``partial`` (name/keyword match without
        complete dose or route), and ``missed`` actions. Coverage is weighted
        full=1.0 and partial=0.5; continue placeholders are not coverable.
    """
    covered: list[str] = []
    partial: list[str] = []
    missed: list[str] = []
    for gt in gt_actions:
        if normalize(gt) == _CONTINUE_NORM:
            continue
        levels = {match_level(agent, gt) for agent in agent_actions}
        if "full" in levels:
            covered.append(gt)
        elif "partial" in levels:
            partial.append(gt)
        else:
            missed.append(gt)
    total = len(covered) + len(partial) + len(missed)
    weighted = len(covered) * FULL_WEIGHT + len(partial) * PARTIAL_WEIGHT
    return {
        "covered": covered,
        "partial": partial,
        "missed": missed,
        "coverage_rate": weighted / total if total else 1.0,
    }


def classify_action_extras(
    agent_actions: list[str],
    gt_actions: list[str],
    prior_meds: list[str] | None = None,
    action_statuses: list[str] | None = None,
) -> dict[str, list[str]]:
    """Separate label-unmatched actions from detectable redundancies.

    ``unmatched`` contains distinct predicted actions that do not match a
    recorded ground-truth action. This is a label-agreement category, not a
    claim that the action is clinically false or unsupported.

    ``redundant`` contains exact repeated predictions, or medication actions
    referring to a medication already active in the supplied turn, unless that
    action also matches a recorded ground-truth action. These conservative
    rules do not infer broader clinical equivalence.
    """
    prior_meds = [normalize(m) for m in (prior_meds or [])]
    unmatched: list[str] = []
    redundant: list[str] = []
    seen: set[str] = set()
    for index, action in enumerate(agent_actions):
        status = (
            action_statuses[index]
            if action_statuses is not None and index < len(action_statuses)
            else None
        )
        action_norm = normalize(action)
        if action_norm == _CONTINUE_NORM:
            continue
        if action_norm in seen:
            redundant.append(action)
            continue
        seen.add(action_norm)
        if any(actions_match(action, gt) for gt in gt_actions):
            continue
        if status == "ongoing":
            redundant.append(action)
            continue
        parsed = parse_action(action)
        if parsed["kind"] == "medication" and any(
            _names_match(parsed["name"], med) for med in prior_meds
        ):
            redundant.append(action)
            continue
        unmatched.append(action)
    return {"unmatched": unmatched, "redundant": redundant}


def continue_violations(agent_actions: list[str]) -> list[str]:
    """Return agent actions that are not ``Continue current management``."""
    return [a for a in agent_actions if normalize(a) != _CONTINUE_NORM]


def _is_continue_turn(gt_actions: list[str]) -> bool:
    """True when every ground-truth action is the continue placeholder."""
    return bool(gt_actions) and all(normalize(g) == _CONTINUE_NORM for g in gt_actions)


def _prior_meds(turn: dict[str, Any]) -> list[str]:
    """Drug names already active for the patient at this turn."""
    meds = (turn.get("available_data") or {}).get("medications") or []
    return [
        str(m.get("drug", "")) for m in meds if isinstance(m, dict) and m.get("drug")
    ]


def evaluate_turn(
    turn: dict[str, Any],
    agent_actions: list[str],
    action_statuses: list[str] | None = None,
) -> dict[str, Any]:
    """Run deterministic label-coverage, unmatched, and redundancy checks.

    Extra recommendations not present in retrospective labels are reported as
    unmatched, not clinical hallucinations. Only exact duplicate actions and
    actions referring to already-active medications are classified redundant.
    """
    gt_actions = turn.get("ground_truth_actions") or []
    cov = coverage(agent_actions, gt_actions)
    extras = classify_action_extras(
        agent_actions,
        gt_actions,
        prior_meds=_prior_meds(turn),
        action_statuses=action_statuses,
    )
    unmatched = extras["unmatched"]
    redundant = extras["redundant"]
    is_continue = _is_continue_turn(gt_actions)
    violations = continue_violations(agent_actions) if is_continue else []
    n_gt = len(cov["covered"]) + len(cov["partial"]) + len(cov["missed"])
    numerator = len(cov["covered"]) * FULL_WEIGHT + len(cov["partial"]) * PARTIAL_WEIGHT

    if is_continue:
        reward = 1.0 if not violations else 0.0
        coverage_reward = reward
        omission_rate = 0.0
    else:
        denominator = n_gt + len(unmatched) + len(redundant)
        reward = numerator / denominator if denominator else 1.0
        coverage_reward = numerator / n_gt if n_gt else 1.0
        omission_rate = len(cov["missed"]) / n_gt if n_gt else 0.0

    non_continue_actions = [
        action for action in agent_actions if normalize(action) != _CONTINUE_NORM
    ]
    action_count = len(non_continue_actions)
    return {
        "turn_id": turn.get("turn_id"),
        "turn_type": turn.get("turn_type"),
        "deterministic_reward": reward,
        "coverage_reward": coverage_reward,
        "coverage_rate": cov["coverage_rate"],
        "omission_rate": omission_rate,
        "unmatched_rate": len(unmatched) / action_count if action_count else 0.0,
        "redundancy_rate": len(redundant) / action_count if action_count else 0.0,
        "missed_actions": cov["missed"],
        "partial_actions": cov["partial"],
        "unmatched_actions": unmatched,
        "redundant_actions": redundant,
        "continue_violations": violations,
    }


def validate_pair(
    benchmark: dict[str, Any], trajectory: dict[str, Any]
) -> dict[int, dict[str, Any]]:
    """Check trajectory/benchmark compatibility and index trajectory turns.

    Returns:
        Mapping of turn_id -> trajectory turn dict.

    Raises:
        ValueError: If patient ids disagree or a benchmark turn has no
            matching trajectory turn.
        TypeError: If the trajectory has no ``turns`` list.
    """
    if trajectory.get("patient_id") != benchmark.get("patient_id"):
        raise ValueError(
            f"patient_id mismatch: benchmark {benchmark.get('patient_id')} "
            f"vs trajectory {trajectory.get('patient_id')}"
        )
    traj_turns = trajectory.get("turns")
    if not isinstance(traj_turns, list):
        raise TypeError("trajectory must contain a 'turns' list")
    traj_by_id = {t.get("turn_id"): t for t in traj_turns}
    missing = [
        t["turn_id"] for t in benchmark["turns"] if t["turn_id"] not in traj_by_id
    ]
    if missing:
        raise ValueError(f"trajectory is missing turns: {missing}")
    return traj_by_id


def evaluate_trajectory(
    benchmark: dict[str, Any], trajectory: dict[str, Any]
) -> dict[str, Any]:
    """Score a trajectory deterministically without a judge call.

    Agreement with recorded actions is retrospective-label agreement, not
    clinical accuracy. Unmatched actions and detectable redundancies are
    reported as separate categories.
    """
    traj_by_id = validate_pair(benchmark, trajectory)
    turn_scores = []
    for turn in benchmark["turns"]:
        traj_turn = traj_by_id[turn["turn_id"]]
        score = evaluate_turn(
            turn,
            traj_turn.get("agent_actions") or [],
            action_statuses=[
                str(action.get("status", ""))
                for action in (traj_turn.get("structured_actions") or [])
                if isinstance(action, dict)
            ],
        )
        score["action_parse_status"] = traj_turn.get(
            "action_parse_status", "not_recorded"
        )
        turn_scores.append(score)
    rewards = [score["deterministic_reward"] for score in turn_scores]
    coverage_rewards = [score["coverage_reward"] for score in turn_scores]

    total_gt = 0
    total_missed = 0
    total_unmatched = 0
    total_redundant = 0
    for turn, score in zip(benchmark["turns"], turn_scores, strict=True):
        gt_actions = turn.get("ground_truth_actions") or []
        if not _is_continue_turn(gt_actions):
            total_gt += sum(
                normalize(action) != _CONTINUE_NORM for action in gt_actions
            )
        total_missed += len(score["missed_actions"])
        total_unmatched += len(score["unmatched_actions"])
        total_redundant += len(score["redundant_actions"])

    failed: list[dict[str, Any]] = []
    for score in turn_scores:
        for missed in score["missed_actions"]:
            failed.append(
                {"turn_id": score["turn_id"], "kind": "missed", "action": missed}
            )
        for unmatched in score["unmatched_actions"]:
            failed.append(
                {"turn_id": score["turn_id"], "kind": "unmatched", "action": unmatched}
            )
        for redundant in score["redundant_actions"]:
            failed.append(
                {"turn_id": score["turn_id"], "kind": "redundant", "action": redundant}
            )
        for violation in score["continue_violations"]:
            failed.append(
                {
                    "turn_id": score["turn_id"],
                    "kind": "continue_violation",
                    "action": violation,
                }
            )

    total_agent_actions = sum(
        normalize(action) != _CONTINUE_NORM
        for turn in benchmark["turns"]
        for action in (traj_by_id[turn["turn_id"]].get("agent_actions") or [])
    )
    return {
        "patient_id": benchmark.get("patient_id"),
        "scoring_protocol": SCORING_SCHEMA_VERSION,
        "response_protocol": trajectory.get(
            "response_protocol", "legacy_or_unspecified"
        ),
        "num_turns": len(turn_scores),
        "response_parse_failures": [
            score["turn_id"]
            for score in turn_scores
            if score["action_parse_status"] == "invalid"
        ],
        "turn_scores": turn_scores,
        "deterministic_reward": sum(rewards) / len(rewards) if rewards else 0.0,
        "coverage_reward": (
            sum(coverage_rewards) / len(coverage_rewards) if coverage_rewards else 0.0
        ),
        "omission_rate": total_missed / total_gt if total_gt else 0.0,
        "unmatched_rate": (
            total_unmatched / total_agent_actions if total_agent_actions else 0.0
        ),
        "redundancy_rate": (
            total_redundant / total_agent_actions if total_agent_actions else 0.0
        ),
        "failed_actions": failed,
    }
