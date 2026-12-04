"""Unit tests for medharnessbench.deterministic (LLM-free checks)."""

from __future__ import annotations

import pytest

from medharnessbench import deterministic as det

TURN = {
    "turn_id": 7,
    "turn_type": "routine",
    "ground_truth_actions": ["Started Insulin 0 UNIT, SC"],
    "available_data": {
        "medications": [{"drug": "Ranitidine", "dose": "50 MG", "route": "PO/NG"}]
    },
}

HEPARIN_1 = "Administered Heparin Sodium (Prophylaxis) (total 1.0 dose, 1 records)"
HEPARIN_2 = "Administered Heparin Sodium (Prophylaxis) (total 2.0 dose, 1 records)"


class TestParseAction:
    def test_started_medication(self) -> None:
        parsed = det.parse_action("Started Insulin 0 UNIT, SC")
        assert parsed["kind"] == "medication"
        assert parsed["name"] == "insulin"
        assert (parsed["dose"], parsed["unit"]) == (0.0, "unit")
        assert parsed["route"] == "sc"

    def test_administered_total(self) -> None:
        parsed = det.parse_action(
            "Administered Heparin Sodium (Prophylaxis) (total 1.0 dose, 1 records)"
        )
        assert parsed["kind"] == "medication"
        assert parsed["name"] == "heparin sodium"
        assert (parsed["dose"], parsed["unit"]) == (1.0, "dose")

    def test_transfer_discharge_procedure_continue(self) -> None:
        assert det.parse_action("Transferred to CVICU") == {
            "kind": "transfer",
            "name": "cvicu",
        }
        assert det.parse_action("Discharged to HOME") == {
            "kind": "discharge",
            "name": "home",
        }
        assert det.parse_action("Procedure: 18 Gauge") == {
            "kind": "procedure",
            "name": "18 gauge",
        }
        assert det.parse_action("Continue current management") == {
            "kind": "continue",
            "name": "",
        }

    def test_unknown_format_is_other(self) -> None:
        assert det.parse_action("Something odd")["kind"] == "other"


class TestActionsMatch:
    @pytest.mark.parametrize(
        ("agent", "gt", "expected"),
        [
            ("Started Insulin 0 UNIT, SC", "Started Insulin 0 UNIT, SC", True),
            ("started insulin 0 unit, sc", "Started Insulin 0 UNIT, SC", True),
            ("Started Insulin, SC", "Started Insulin 0 UNIT, SC", True),
            ("Started Insulin 10 UNIT, SC", "Started Insulin 0 UNIT, SC", False),
            ("Started Heparin 0 UNIT, SC", "Started Insulin 0 UNIT, SC", False),
            (
                "Transferred to CVICU",
                "Transferred to Cardiac Vascular Intensive Care Unit (CVICU)",
                True,
            ),
            ("Discharged to HOME", "Discharged to HOME", True),
            ("Discharged to REHAB", "Discharged to HOME", False),
            (HEPARIN_1, HEPARIN_1, True),
            (HEPARIN_2, HEPARIN_1, False),
            ("Continue current management", "Started Insulin 0 UNIT, SC", False),
            ("Procedure: 18 Gauge", "Procedure: 18 Gauge", True),
            ("Administer insulin 0 units subcutaneously", "Started Insulin 0 UNIT, SC", True),
            ("Insulin is listed in the medication history", "Started Insulin 0 UNIT, SC", False),
            ("Do not administer insulin", "Started Insulin 0 UNIT, SC", False),
            ("Administer insulin 10 units SC", "Started Insulin 0 UNIT, SC", False),
            ("Transfer the patient to CVICU", "Transferred to Cardiac Vascular Intensive Care Unit (CVICU)", True),
            ("Discharge the patient home", "Discharged to HOME", True),
        ],
    )
    def test_matching_rules(self, agent: str, gt: str, expected: bool) -> None:
        assert det.actions_match(agent, gt) is expected


class TestCoverage:
    def test_free_form_medication_match_gets_partial_credit(self) -> None:
        cov = det.coverage(
            ["Administer insulin"], ["Started Insulin 0 UNIT, SC"]
        )
        assert cov["covered"] == []
        assert cov["partial"] == ["Started Insulin 0 UNIT, SC"]
        assert cov["missed"] == []
        assert cov["coverage_rate"] == pytest.approx(0.5)

    def test_mixed_hit_and_miss(self) -> None:
        cov = det.coverage(
            ["Started Insulin 0 UNIT, SC", "Started Aspirin 81 MG, PO"],
            ["Started Insulin 0 UNIT, SC", "Discharged to HOME"],
        )
        assert cov["covered"] == ["Started Insulin 0 UNIT, SC"]
        assert cov["missed"] == ["Discharged to HOME"]
        assert cov["coverage_rate"] == pytest.approx(0.5)

    def test_continue_gt_is_not_coverable(self) -> None:
        cov = det.coverage(
            ["Continue current management"], ["Continue current management"]
        )
        assert cov["covered"] == [] and cov["missed"] == []
        assert cov["coverage_rate"] == 1.0


class TestActionExtraClassification:
    def test_action_not_in_recorded_labels_is_unmatched(self) -> None:
        result = det.classify_action_extras(
            ["Started Aspirin 81 MG, PO"], ["Started Insulin 0 UNIT, SC"]
        )
        assert result == {
            "unmatched": ["Started Aspirin 81 MG, PO"],
            "redundant": [],
        }

    def test_prior_med_is_reported_as_redundant(self) -> None:
        result = det.classify_action_extras(
            ["Started Ranitidine 50 MG, PO"],
            ["Started Insulin 0 UNIT, SC"],
            prior_meds=["Ranitidine"],
        )
        assert result == {
            "unmatched": [],
            "redundant": ["Started Ranitidine 50 MG, PO"],
        }

    def test_agent_marked_ongoing_action_is_reported_as_redundant(self) -> None:
        result = det.classify_action_extras(
            ["Continue routine monitoring"],
            ["Started Insulin 0 UNIT, SC"],
            action_statuses=["ongoing"],
        )
        assert result == {"unmatched": [], "redundant": ["Continue routine monitoring"]}

    def test_exact_duplicate_is_reported_as_redundant(self) -> None:
        action = "Check CBC"
        result = det.classify_action_extras(
            [action, action], ["Started Insulin 0 UNIT, SC"]
        )
        assert result == {"unmatched": [action], "redundant": [action]}

    def test_duplicate_in_scorecard_has_separate_rate(self) -> None:
        result = det.evaluate_turn(
            TURN, ["Started Insulin 0 UNIT, SC", "Started Insulin 0 UNIT, SC"]
        )
        assert result["unmatched_actions"] == []
        assert result["redundant_actions"] == ["Started Insulin 0 UNIT, SC"]
        assert result["redundancy_rate"] == pytest.approx(0.5)

    def test_matching_gt_action_is_neither_extra_category(self) -> None:
        assert det.classify_action_extras(
            ["Started Insulin 0 UNIT, SC"], ["Started Insulin 0 UNIT, SC"]
        ) == {"unmatched": [], "redundant": []}


class TestContinueViolations:
    def test_non_continue_actions_flagged(self) -> None:
        result = det.continue_violations(
            ["Continue current management", "Started Aspirin 81 MG, PO"]
        )
        assert result == ["Started Aspirin 81 MG, PO"]

    def test_pure_continue_passes(self) -> None:
        assert det.continue_violations(["Continue current management"]) == []


class TestEvaluateTurn:
    def test_continue_turn_with_new_order_scores_zero(self) -> None:
        turn = {
            "turn_id": 1,
            "turn_type": "initial",
            "ground_truth_actions": ["Continue current management"],
            "available_data": {},
        }
        result = det.evaluate_turn(turn, ["Started Aspirin 81 MG, PO"])
        assert result["deterministic_reward"] == 0.0
        assert result["continue_violations"] == ["Started Aspirin 81 MG, PO"]

    def test_reward_counts_unmatched_actions_in_denominator(self) -> None:
        result = det.evaluate_turn(
            TURN, ["Started Insulin 0 UNIT, SC", "Started Aspirin 81 MG, PO"]
        )
        assert result["deterministic_reward"] == pytest.approx(1 / 2)
        assert result["missed_actions"] == []
        assert result["unmatched_actions"] == ["Started Aspirin 81 MG, PO"]

    def test_partial_match_scores_half(self) -> None:
        result = det.evaluate_turn(TURN, ["Administer insulin"])
        assert result["deterministic_reward"] == pytest.approx(0.5)
        assert result["partial_actions"] == ["Started Insulin 0 UNIT, SC"]
        assert result["missed_actions"] == []
        assert result["unmatched_actions"] == []
        assert result["redundant_actions"] == []

    def test_perfect_match_scores_one(self) -> None:
        result = det.evaluate_turn(TURN, ["Started Insulin 0 UNIT, SC"])
        assert result["deterministic_reward"] == 1.0
        assert result["coverage_rate"] == 1.0


class TestValidatePair:
    def test_patient_id_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="patient_id mismatch"):
            det.validate_pair({"patient_id": "1", "turns": []}, {"patient_id": "2"})

    def test_missing_turns_raise(self) -> None:
        bench = {"patient_id": "1", "turns": [{"turn_id": 1}, {"turn_id": 2}]}
        traj = {"patient_id": "1", "turns": [{"turn_id": 1}]}
        with pytest.raises(ValueError, match="missing turns"):
            det.validate_pair(bench, traj)

    def test_malformed_turns_raise(self) -> None:
        with pytest.raises(TypeError, match="turns"):
            det.validate_pair(
                {"patient_id": "1", "turns": []},
                {"patient_id": "1", "turns": "nope"},
            )


class TestEdgeCases:
    """Edge-case tests for parse_action, match_level, and coverage."""

    def test_duplicate_gt_actions_in_coverage(self) -> None:
        """Duplicate GT actions should both be coverable."""
        gt = ["Procedure: 18 Gauge", "Procedure: 18 Gauge"]
        agent = ["Procedure: 18 Gauge"]
        cov = det.coverage(agent, gt)
        # With one agent action matching both identical GTs, both get covered
        assert len(cov["covered"]) == 2
        assert len(cov["missed"]) == 0
        assert cov["coverage_rate"] == 1.0

    def test_multi_word_drug_name_match(self) -> None:
        """Multi-word drug names like Magnesium Sulfate should match via keywords."""
        agent = "Start Magnesium Sulfate"
        gt = "Started Magnesium Sulfate 2 gm, IV"
        assert det.actions_match(agent, gt)
        level = det.match_level(agent, gt)
        assert level == "partial"

    def test_multi_word_drug_full_match(self) -> None:
        """Exact dose+route should give full match."""
        agent = "Started Magnesium Sulfate 2 gm, IV"
        gt = "Started Magnesium Sulfate 2 gm, IV"
        assert det.match_level(agent, gt) == "full"

    def test_dose_zero_matches_zero(self) -> None:
        """Agent specifying dose 0 should still match GT with dose 0."""
        agent = "Started Insulin 0 UNIT, SC"
        gt = "Started Insulin 0 UNIT, SC"
        assert det.match_level(agent, gt) == "full"

    def test_magnesium_short_name_via_keywords(self) -> None:
        """Agent writing 'Start Magnesium' should keyword-match 'Started Magnesium Sulfate'."""
        agent = "Start Magnesium"
        gt = "Started Magnesium Sulfate 2 gm, IV"
        assert det.actions_match(agent, gt)
        assert det.match_level(agent, gt) == "partial"

    def test_multi_word_procedure_match(self) -> None:
        """'Procedure: Arterial Line' should match itself."""
        assert det.match_level(
            "Procedure: Arterial Line", "Procedure: Arterial Line"
        ) == "full"


class TestActionCategoryEvaluateTurnFields:
    """Verify the coverage, omission, unmatched, and redundancy fields."""

    def test_coverage_reward_equals_coverage_rate_on_non_continue(self) -> None:
        """On non-continue turns, coverage_reward equals coverage_rate."""
        turn = {
            "turn_id": 1,
            "turn_type": "routine",
            "ground_truth_actions": ["Started Insulin 0 UNIT, SC"],
            "available_data": {"medications": []},
        }
        result = det.evaluate_turn(turn, ["Started Insulin 0 UNIT, SC"])
        assert result["coverage_reward"] == result["coverage_rate"]

    def test_coverage_reward_higher_than_legacy_when_unmatched_present(self) -> None:
        """When unmatched actions exist, coverage_reward > legacy_reward."""
        turn = {
            "turn_id": 1,
            "turn_type": "routine",
            "ground_truth_actions": ["Started Insulin 0 UNIT, SC"],
            "available_data": {"medications": []},
        }
        result = det.evaluate_turn(
            turn, ["Started Insulin 0 UNIT, SC", "Started Aspirin 81 MG, PO"]
        )
        assert result["coverage_reward"] > result["deterministic_reward"]
        assert result["coverage_reward"] == 1.0
        assert result["deterministic_reward"] == 1 / 2

    def test_omission_rate_one_minus_coverage_reward(self) -> None:
        """On non-continue turns, omission_rate = 1 - coverage_reward."""
        turn = {
            "turn_id": 1,
            "turn_type": "routine",
            "ground_truth_actions": ["Started Insulin 0 UNIT, SC"],
            "available_data": {"medications": []},
        }
        # Agent misses the GT entirely
        result = det.evaluate_turn(turn, ["Started Aspirin 81 MG, PO"])
        assert result["omission_rate"] == 1.0
        assert result["coverage_reward"] == 0.0

    def test_unmatched_rate_on_pure_unmatched_turn(self) -> None:
        """When all agent actions are unmatched, unmatched_rate = 1.0."""
        turn = {
            "turn_id": 1,
            "turn_type": "routine",
            "ground_truth_actions": ["Started Insulin 0 UNIT, SC"],
            "available_data": {"medications": []},
        }
        result = det.evaluate_turn(
            turn, ["Started Aspirin 81 MG, PO", "Check CBC"]
        )
        assert result["unmatched_rate"] == 1.0

    def test_unmatched_rate_on_mixed_turn(self) -> None:
        """Mix of matched and unmatched actions."""
        turn = {
            "turn_id": 1,
            "turn_type": "routine",
            "ground_truth_actions": ["Started Insulin 0 UNIT, SC"],
            "available_data": {"medications": []},
        }
        result = det.evaluate_turn(
            turn, ["Started Insulin 0 UNIT, SC", "Started Aspirin 81 MG, PO"]
        )
        # 1 matched + 1 unmatched out of 2 total non-continue actions
        assert result["unmatched_rate"] == 0.5

    def test_continue_turn_new_fields(self) -> None:
        """Continue turns should still set omission_rate=0 and unmatched_rate=0."""
        turn = {
            "turn_id": 1,
            "turn_type": "initial",
            "ground_truth_actions": ["Continue current management"],
            "available_data": {},
        }
        result = det.evaluate_turn(
            turn, ["Continue current management", "Check CBC"]
        )
        assert result["omission_rate"] == 0.0
        assert result["unmatched_rate"] == 1.0
        assert result["redundancy_rate"] == 0.0
        assert result["unmatched_actions"] == ["Check CBC"]
        assert result["coverage_reward"] == 0.0


class TestEvaluateTrajectory:
    def test_gt_as_answer_scores_full(self) -> None:
        bench = {
            "patient_id": "1",
            "turns": [
                {**TURN, "turn_id": 1},
                {
                    "turn_id": 2,
                    "turn_type": "discharge",
                    "ground_truth_actions": ["Discharged to HOME"],
                    "available_data": {},
                },
            ],
        }
        traj = {
            "patient_id": "1",
            "turns": [
                {"turn_id": 1, "agent_actions": ["Started Insulin 0 UNIT, SC"]},
                {"turn_id": 2, "agent_actions": ["Discharged to HOME"]},
            ],
        }
        card = det.evaluate_trajectory(bench, traj)
        assert card["deterministic_reward"] == 1.0
        assert card["coverage_reward"] == 1.0
        assert card["omission_rate"] == pytest.approx(0.0)
        assert card["unmatched_rate"] == pytest.approx(0.0)
        assert card["redundancy_rate"] == pytest.approx(0.0)
        assert card["failed_actions"] == []
        assert card["num_turns"] == 2

    def test_trajectory_has_new_aggregate_fields(self) -> None:
        """evaluate_trajectory should output coverage_reward, omission_rate,
        unmatched_rate at the top level."""
        bench = {
            "patient_id": "1",
            "turns": [
                {**TURN, "turn_id": 1},
                {
                    "turn_id": 2,
                    "turn_type": "routine",
                    "ground_truth_actions": ["Continue current management"],
                    "available_data": {},
                },
            ],
        }
        traj = {
            "patient_id": "1",
            "turns": [
                {"turn_id": 1, "agent_actions": ["Started Insulin 0 UNIT, SC"]},
                {"turn_id": 2, "agent_actions": ["Continue current management"]},
            ],
        }
        card = det.evaluate_trajectory(bench, traj)
        assert "coverage_reward" in card
        assert "omission_rate" in card
        assert "unmatched_rate" in card
        assert "redundancy_rate" in card
        assert "hallucination_rate" not in card
        assert card["coverage_reward"] == 1.0
        assert card["omission_rate"] == pytest.approx(0.0)

    def test_invalid_response_turn_is_explicit_in_scorecard(self) -> None:
        bench = {"patient_id": "1", "turns": [{**TURN, "turn_id": 7}]}
        trajectory = {
            "patient_id": "1",
            "response_protocol": "structured-actions-v1",
            "turns": [
                {
                    "turn_id": 7,
                    "agent_actions": [],
                    "action_parse_status": "invalid",
                }
            ],
        }
        card = det.evaluate_trajectory(bench, trajectory)
        assert card["response_protocol"] == "structured-actions-v1"
        assert card["scoring_protocol"] == det.SCORING_SCHEMA_VERSION
        assert card["response_parse_failures"] == [7]
        assert card["turn_scores"][0]["action_parse_status"] == "invalid"

    def test_failed_actions_aggregated(self) -> None:
        bench = {
            "patient_id": "1",
            "turns": [
                {**TURN, "turn_id": 1},
                {
                    "turn_id": 2,
                    "turn_type": "routine",
                    "ground_truth_actions": ["Continue current management"],
                    "available_data": {},
                },
            ],
        }
        traj = {
            "patient_id": "1",
            "turns": [
                {
                    "turn_id": 1,
                    "agent_actions": ["Started Aspirin 81 MG, PO"],
                },
                {"turn_id": 2, "agent_actions": ["Started Insulin 0 UNIT, SC"]},
            ],
        }
        card = det.evaluate_trajectory(bench, traj)
        kinds = {(f["turn_id"], f["kind"]) for f in card["failed_actions"]}
        assert (1, "missed") in kinds
        assert (1, "unmatched") in kinds
        assert (2, "continue_violation") in kinds
        assert card["deterministic_reward"] == pytest.approx((0.0 + 0.0) / 2)
