#!/usr/bin/env python3
"""Tests for bounded_search.py deterministic autotuning planner."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from bounded_search import (
    SearchCandidate,
    SearchObservation,
    SearchPlan,
    SearchPolicy,
    SearchProbe,
    plan_search,
)


def _policy(**overrides):
    base = {
        "budget_seconds": 100.0,
        "max_probes": 10,
        "top_k": 2,
        "promising_repeats": 2,
        "minimum_improvement": 0.05,
        "plateau_patience": 2,
        "near_best_fraction": 0.1,
    }
    base.update(overrides)
    return SearchPolicy(**base)


def _candidate(cid, stage=0, est=1.0, parent=None, eligible=True):
    return SearchCandidate(cid, stage, est, parent, eligible)


def _obs(cid, repeat=0, elapsed=1.0, score=1.0, valid=True):
    return SearchObservation(cid, repeat, elapsed, score, valid)


class TestValidation:
    def test_no_candidates_raises(self):
        with pytest.raises(ValueError, match="search_candidates_required"):
            plan_search([], [], _policy(), elapsed_seconds=0.0)

    def test_nonpositive_budget_raises(self):
        with pytest.raises(ValueError, match="budget_seconds"):
            plan_search([_candidate("a")], [], _policy(budget_seconds=0.0), elapsed_seconds=0.0)

    def test_negative_budget_raises(self):
        with pytest.raises(ValueError, match="budget_seconds"):
            plan_search([_candidate("a")], [], _policy(budget_seconds=-1.0), elapsed_seconds=0.0)

    def test_bool_budget_raises_type(self):
        with pytest.raises(TypeError, match="budget_seconds"):
            plan_search([_candidate("a")], [], _policy(budget_seconds=True), elapsed_seconds=0.0)

    def test_zero_max_probes_raises(self):
        with pytest.raises(ValueError, match="probe_limit_and_top_k"):
            plan_search([_candidate("a")], [], _policy(max_probes=0), elapsed_seconds=0.0)

    def test_zero_top_k_raises(self):
        with pytest.raises(ValueError, match="probe_limit_and_top_k"):
            plan_search([_candidate("a")], [], _policy(top_k=0), elapsed_seconds=0.0)

    def test_bool_max_probes_raises_type(self):
        with pytest.raises(TypeError, match="probe_limit_and_top_k"):
            plan_search([_candidate("a")], [], _policy(max_probes=True), elapsed_seconds=0.0)

    def test_single_promising_repeat_raises(self):
        with pytest.raises(ValueError, match="promising_candidates_require"):
            plan_search([_candidate("a")], [], _policy(promising_repeats=1), elapsed_seconds=0.0)

    def test_bool_promising_repeats_raises_type(self):
        with pytest.raises(TypeError, match="repeat_and_plateau"):
            plan_search([_candidate("a")], [], _policy(promising_repeats=True), elapsed_seconds=0.0)

    def test_single_plateau_patience_raises(self):
        with pytest.raises(ValueError, match="plateau_patience_must_avoid"):
            plan_search([_candidate("a")], [], _policy(plateau_patience=1), elapsed_seconds=0.0)

    def test_minimum_improvement_ge_one_raises(self):
        with pytest.raises(ValueError, match="minimum_improvement_must_be_between"):
            plan_search(
                [_candidate("a")], [], _policy(minimum_improvement=1.0), elapsed_seconds=0.0
            )

    def test_negative_minimum_improvement_raises(self):
        with pytest.raises(ValueError, match="minimum_improvement"):
            plan_search(
                [_candidate("a")], [], _policy(minimum_improvement=-0.1), elapsed_seconds=0.0
            )

    def test_near_best_fraction_ge_one_raises(self):
        with pytest.raises(ValueError, match="near_best_fraction_must_be_between"):
            plan_search([_candidate("a")], [], _policy(near_best_fraction=1.0), elapsed_seconds=0.0)

    def test_negative_near_best_fraction_raises(self):
        with pytest.raises(ValueError, match="near_best_fraction"):
            plan_search(
                [_candidate("a")], [], _policy(near_best_fraction=-0.1), elapsed_seconds=0.0
            )

    def test_negative_elapsed_raises(self):
        with pytest.raises(ValueError, match="elapsed_seconds"):
            plan_search([_candidate("a")], [], _policy(), elapsed_seconds=-1.0)

    def test_empty_candidate_id_raises(self):
        with pytest.raises(ValueError, match="candidate_id_required"):
            plan_search([_candidate("")], [], _policy(), elapsed_seconds=0.0)

    def test_duplicate_candidate_ids_raise(self):
        with pytest.raises(ValueError, match="candidate_ids_must_be_unique"):
            plan_search([_candidate("a"), _candidate("a")], [], _policy(), elapsed_seconds=0.0)

    def test_negative_stage_raises(self):
        with pytest.raises(ValueError, match="candidate_stage_must_be_nonnegative"):
            plan_search([_candidate("a", stage=-1)], [], _policy(), elapsed_seconds=0.0)

    def test_bool_stage_raises(self):
        with pytest.raises(ValueError, match="candidate_stage_must_be_nonnegative"):
            plan_search([_candidate("a", stage=True)], [], _policy(), elapsed_seconds=0.0)

    def test_zero_estimate_raises(self):
        with pytest.raises(ValueError, match="candidate_estimate"):
            plan_search([_candidate("a", est=0.0)], [], _policy(), elapsed_seconds=0.0)

    def test_nonbool_eligible_raises_type(self):
        with pytest.raises(TypeError, match="candidate_eligibility_must_be_boolean"):
            plan_search(
                [SearchCandidate("a", 0, 1.0, None, "yes")], [], _policy(), elapsed_seconds=0.0
            )

    def test_noncontiguous_stages_raise(self):
        with pytest.raises(ValueError, match="candidate_stages_must_be_contiguous"):
            plan_search(
                [_candidate("a", stage=0), _candidate("b", stage=2, parent="a")],
                [],
                _policy(),
                elapsed_seconds=0.0,
            )

    def test_stage_zero_with_parent_raises(self):
        with pytest.raises(ValueError, match="coarse_candidate_cannot_have_parent"):
            plan_search([_candidate("a", stage=0, parent="x")], [], _policy(), elapsed_seconds=0.0)

    def test_refinement_missing_parent_raises(self):
        with pytest.raises(ValueError, match="refinement_candidate_requires"):
            plan_search(
                [_candidate("a", stage=0), _candidate("b", stage=1, parent="missing")],
                [],
                _policy(),
                elapsed_seconds=0.0,
            )

    def test_refinement_wrong_parent_stage_raises(self):
        # Contiguous stages 0,1,2; stage-2 candidate's parent must be at stage 1.
        with pytest.raises(ValueError, match="refinement_candidate_requires"):
            plan_search(
                [
                    _candidate("a", stage=0),
                    _candidate("mid", stage=1, parent="a"),
                    _candidate("b", stage=2, parent="a"),
                ],
                [],
                _policy(),
                elapsed_seconds=0.0,
            )

    def test_observation_unknown_candidate_raises(self):
        with pytest.raises(ValueError, match="observation_candidate_unknown"):
            plan_search([_candidate("a")], [_obs("z")], _policy(), elapsed_seconds=0.0)

    def test_duplicate_repeat_raises(self):
        with pytest.raises(ValueError, match="duplicate_candidate_repeat"):
            plan_search(
                [_candidate("a")],
                [_obs("a", 0), _obs("a", 0)],
                _policy(),
                elapsed_seconds=0.0,
            )

    def test_repeat_exceeds_policy_raises(self):
        with pytest.raises(ValueError, match="observation_repeat_exceeds_policy"):
            plan_search(
                [_candidate("a")],
                [_obs("a", 0), _obs("a", 1), _obs("a", 2)],
                _policy(promising_repeats=2),
                elapsed_seconds=0.0,
            )

    def test_zero_elapsed_observation_raises(self):
        with pytest.raises(ValueError, match="observation_elapsed_seconds_must_be_positive"):
            plan_search([_candidate("a")], [_obs("a", elapsed=0.0)], _policy(), elapsed_seconds=0.0)

    def test_valid_observation_without_score_raises(self):
        with pytest.raises(ValueError, match="valid_observation_score_required"):
            plan_search([_candidate("a")], [_obs("a", score=None)], _policy(), elapsed_seconds=0.0)

    def test_invalid_observation_with_score_raises(self):
        with pytest.raises(ValueError, match="invalid_observation_cannot_have_score"):
            plan_search(
                [_candidate("a")],
                [_obs("a", valid=False, score=1.0)],
                _policy(),
                elapsed_seconds=0.0,
            )

    def test_noncontiguous_repeat_indices_raise(self):
        with pytest.raises(ValueError, match="candidate_repeat_indices_must_be_contiguous"):
            plan_search(
                [_candidate("a")],
                [_obs("a", 0), _obs("a", 2)],
                _policy(promising_repeats=3),
                elapsed_seconds=0.0,
            )

    def test_observations_exceed_probe_limit_raises(self):
        with pytest.raises(ValueError, match="observations_exceed_probe_limit"):
            plan_search(
                [_candidate("a")],
                [_obs("a", 0), _obs("a", 1)],
                _policy(max_probes=1, promising_repeats=2),
                elapsed_seconds=0.0,
            )


class TestPlanning:
    def test_no_eligible_candidates(self):
        plan = plan_search([_candidate("a", eligible=False)], [], _policy(), elapsed_seconds=0.0)
        assert plan.stop_reason == "no_eligible_candidates"
        assert plan.probes == ()
        assert plan.best_candidate_id is None

    def test_first_coarse_probe(self):
        plan = plan_search([_candidate("a", est=2.0)], [], _policy(), elapsed_seconds=0.0)
        assert len(plan.probes) == 1
        assert plan.probes[0].candidate_id == "a"
        assert plan.probes[0].repeat_index == 0
        assert plan.probes[0].reason == "coarse"
        assert plan.stop_reason == "continue"

    def test_probe_budget_exhausted(self):
        # Two candidates each 60s, budget 100s: only one fits.
        plan = plan_search(
            [_candidate("a", est=60.0), _candidate("b", est=60.0)],
            [],
            _policy(budget_seconds=100.0),
            elapsed_seconds=0.0,
        )
        assert len(plan.probes) == 1
        assert plan.stop_reason == "budget_exhausted"

    def test_probe_limit_reached(self):
        cands = [_candidate(f"c{i}", est=1.0) for i in range(5)]
        plan = plan_search(cands, [], _policy(max_probes=2), elapsed_seconds=0.0)
        assert len(plan.probes) == 2
        assert plan.stop_reason == "probe_limit"

    def test_elapsed_reduces_remaining(self):
        plan = plan_search(
            [_candidate("a", est=10.0)], [], _policy(budget_seconds=100.0), elapsed_seconds=40.0
        )
        assert plan.remaining_seconds == pytest.approx(50.0)

    def test_complete_when_all_measured(self):
        cands = [_candidate("a", est=1.0)]
        obs = [_obs("a", 0, score=1.0), _obs("a", 1, score=1.0)]
        plan = plan_search(cands, obs, _policy(), elapsed_seconds=0.0)
        assert plan.stop_reason == "complete"
        assert plan.best_candidate_id == "a"

    def test_promising_repeat_scheduled(self):
        cands = [_candidate("a", est=1.0)]
        obs = [_obs("a", 0, score=1.0)]
        plan = plan_search(cands, obs, _policy(promising_repeats=3), elapsed_seconds=0.0)
        assert len(plan.probes) == 1
        assert plan.probes[0].reason == "promising_repeat"
        assert plan.probes[0].repeat_index == 1

    def test_best_and_near_best(self):
        cands = [_candidate("a", est=1.0), _candidate("b", est=1.0), _candidate("c", est=1.0)]
        obs = [
            _obs("a", 0, score=1.0),
            _obs("a", 1, score=1.0),
            _obs("b", 0, score=2.0),
            _obs("b", 1, score=2.0),
            _obs("c", 0, score=1.05),
            _obs("c", 1, score=1.05),
        ]
        plan = plan_search(cands, obs, _policy(near_best_fraction=0.1), elapsed_seconds=0.0)
        # best is b (score 2.0); near-best threshold = 2.0*0.9 = 1.8 -> only b
        assert plan.best_candidate_id == "b"
        assert plan.near_best_candidate_ids == ("b",)

    def test_near_best_includes_close_candidates(self):
        cands = [_candidate("a", est=1.0), _candidate("b", est=1.0)]
        obs = [
            _obs("a", 0, score=1.0),
            _obs("a", 1, score=1.0),
            _obs("b", 0, score=0.96),
            _obs("b", 1, score=0.96),
        ]
        plan = plan_search(cands, obs, _policy(near_best_fraction=0.1), elapsed_seconds=0.0)
        # threshold = 1.0*0.9 = 0.9; both a(1.0) and b(0.96) qualify
        assert plan.best_candidate_id == "a"
        assert set(plan.near_best_candidate_ids) == {"a", "b"}

    def test_failed_candidate_excluded_from_scores(self):
        cands = [_candidate("a", est=1.0), _candidate("b", est=1.0)]
        obs = [
            _obs("a", 0, score=1.0),
            _obs("a", 1, score=1.0),
            _obs("b", 0, valid=False, score=None),
        ]
        plan = plan_search(cands, obs, _policy(), elapsed_seconds=0.0)
        assert plan.best_candidate_id == "a"

    def test_ineligible_candidate_not_scored(self):
        cands = [_candidate("a", est=1.0, eligible=False)]
        obs = [_obs("a", 0, score=1.0), _obs("a", 1, score=1.0)]
        plan = plan_search(cands, obs, _policy(), elapsed_seconds=0.0)
        assert plan.best_candidate_id is None

    def test_refinement_stage_uses_promising_parents(self):
        # Higher score is better. stage 0: a (good=5), b (bad=1).
        # top_k=1 -> only a is promising; a_child is the only refinement planned.
        cands = [
            _candidate("a", stage=0, est=1.0),
            _candidate("b", stage=0, est=1.0),
            _candidate("a_child", stage=1, est=1.0, parent="a"),
            _candidate("b_child", stage=1, est=1.0, parent="b"),
        ]
        obs = [
            _obs("a", 0, score=5.0),
            _obs("a", 1, score=5.0),
            _obs("b", 0, score=1.0),
            _obs("b", 1, score=1.0),
        ]
        plan = plan_search(cands, obs, _policy(top_k=1), elapsed_seconds=0.0)
        assert len(plan.probes) == 1
        assert plan.probes[0].candidate_id == "a_child"
        assert plan.probes[0].reason == "refinement"

    def test_plateau_stop(self):
        # Three stages, each with the same best score -> two flat transitions.
        # plateau_patience=2 requires flat_stages >= 2 to stop.
        cands = [
            _candidate("a", stage=0, est=1.0),
            _candidate("a1", stage=1, est=1.0, parent="a"),
            _candidate("a2", stage=2, est=1.0, parent="a1"),
        ]
        obs = [
            _obs("a", 0, score=1.0),
            _obs("a", 1, score=1.0),
            _obs("a1", 0, score=1.0),
            _obs("a1", 1, score=1.0),
            _obs("a2", 0, score=1.0),
            _obs("a2", 1, score=1.0),
        ]
        plan = plan_search(
            cands, obs, _policy(minimum_improvement=0.05, plateau_patience=2), elapsed_seconds=0.0
        )
        assert plan.stop_reason == "plateau"

    def test_budget_exhausted_by_elapsed(self):
        cands = [_candidate("a", est=1.0)]
        obs = [_obs("a", 0, score=1.0), _obs("a", 1, score=1.0)]
        plan = plan_search(cands, obs, _policy(budget_seconds=10.0), elapsed_seconds=10.0)
        assert plan.stop_reason == "budget_exhausted"

    def test_plan_is_dataclass(self):
        plan = plan_search([_candidate("a")], [], _policy(), elapsed_seconds=0.0)
        assert isinstance(plan, SearchPlan)
        assert isinstance(plan.probes[0], SearchProbe)
