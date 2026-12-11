#!/usr/bin/env python3
"""Behavioral tests for the bounded autotuning search planner."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bounded_search import (
    SearchCandidate,
    SearchObservation,
    SearchPolicy,
    plan_search,
)


def policy(**overrides: object) -> SearchPolicy:
    values: dict[str, object] = {
        "budget_seconds": 20.0,
        "max_probes": 20,
        "top_k": 1,
        "promising_repeats": 2,
        "minimum_improvement": 0.02,
        "plateau_patience": 2,
        "near_best_fraction": 0.05,
    }
    values.update(overrides)
    return SearchPolicy(**values)  # type: ignore[arg-type]


class BoundedSearchTests(unittest.TestCase):
    def test_initial_plan_schedules_only_eligible_coarse_candidates(self) -> None:
        candidates = [
            SearchCandidate("coarse-b", 0, 1.0),
            SearchCandidate("coarse-a", 0, 1.0),
            SearchCandidate("rejected", 0, 1.0, eligible=False),
            SearchCandidate("fine-a", 1, 1.0, parent_id="coarse-a"),
        ]

        plan = plan_search(candidates, [], policy(), elapsed_seconds=0.0)

        self.assertEqual(
            [(probe.candidate_id, probe.repeat_index) for probe in plan.probes],
            [("coarse-a", 0), ("coarse-b", 0)],
        )
        self.assertEqual(plan.stop_reason, "continue")
        self.assertEqual(plan.remaining_seconds, 18.0)

    def test_promising_candidate_is_repeated_before_refinement(self) -> None:
        candidates = [
            SearchCandidate("coarse-a", 0, 1.0),
            SearchCandidate("coarse-b", 0, 1.0),
            SearchCandidate("fine-a", 1, 1.0, parent_id="coarse-a"),
            SearchCandidate("fine-b", 1, 1.0, parent_id="coarse-b"),
        ]
        first = [
            SearchObservation("coarse-a", 0, 0.8, 10.0),
            SearchObservation("coarse-b", 0, 0.8, 9.0),
        ]

        plan = plan_search(candidates, first, policy(), elapsed_seconds=1.6)

        self.assertEqual(
            [
                (probe.candidate_id, probe.repeat_index, probe.reason)
                for probe in plan.probes
            ],
            [("coarse-a", 1, "promising_repeat")],
        )
        self.assertEqual(plan.promising_candidate_ids, ("coarse-a",))

    def test_refinement_waits_for_repeated_coarse_measurements(self) -> None:
        candidates = [
            SearchCandidate("coarse-a", 0, 1.0),
            SearchCandidate("fine-a", 1, 1.0, parent_id="coarse-a"),
        ]
        coarse = [
            SearchObservation("coarse-a", 0, 0.8, 10.0),
            SearchObservation("coarse-a", 1, 0.8, 10.1),
        ]

        plan = plan_search(candidates, coarse, policy(), elapsed_seconds=1.6)

        self.assertEqual(
            [
                (probe.candidate_id, probe.repeat_index, probe.reason)
                for probe in plan.probes
            ],
            [("fine-a", 0, "refinement")],
        )

    def test_initial_candidates_are_capped_by_remaining_time_budget(self) -> None:
        candidates = [
            SearchCandidate("coarse-a", 0, 1.0),
            SearchCandidate("coarse-b", 0, 1.0),
            SearchCandidate("coarse-c", 0, 1.0),
        ]

        plan = plan_search(
            candidates,
            [],
            policy(budget_seconds=2.5),
            elapsed_seconds=0.0,
        )

        self.assertEqual(
            [probe.candidate_id for probe in plan.probes], ["coarse-a", "coarse-b"]
        )
        self.assertEqual(plan.stop_reason, "budget_exhausted")
        self.assertEqual(plan.remaining_seconds, 0.5)

    def test_plateau_stops_refinement_and_keeps_near_best_options(self) -> None:
        candidates = [
            SearchCandidate("coarse", 0, 1.0),
            SearchCandidate("fine-1", 1, 1.0, parent_id="coarse"),
            SearchCandidate("fine-2", 2, 1.0, parent_id="fine-1"),
            SearchCandidate("fine-3", 3, 1.0, parent_id="fine-2"),
        ]
        observations = [
            SearchObservation(candidate_id, repeat, 0.8, score)
            for candidate_id, score in (
                ("coarse", 100.0),
                ("fine-1", 99.0),
                ("fine-2", 98.0),
            )
            for repeat in range(2)
        ]

        plan = plan_search(candidates, observations, policy(), elapsed_seconds=4.8)

        self.assertEqual(plan.probes, ())
        self.assertEqual(plan.stop_reason, "plateau")
        self.assertEqual(plan.best_candidate_id, "coarse")
        self.assertEqual(plan.near_best_candidate_ids, ("coarse", "fine-1", "fine-2"))

    def test_probe_count_limit_caps_initial_plan(self) -> None:
        candidates = [
            SearchCandidate("coarse-a", 0, 1.0),
            SearchCandidate("coarse-b", 0, 1.0),
        ]

        plan = plan_search(candidates, [], policy(max_probes=1), elapsed_seconds=0.0)

        self.assertEqual([probe.candidate_id for probe in plan.probes], ["coarse-a"])
        self.assertEqual(plan.stop_reason, "probe_limit")
        self.assertEqual(plan.remaining_seconds, 19.0)

    def test_malformed_policy_limits_are_rejected_at_the_interface(self) -> None:
        with self.assertRaisesRegex(
            TypeError, "probe_limit_and_top_k_must_be_positive_integers"
        ):
            plan_search(
                [SearchCandidate("coarse-a", 0, 1.0)],
                [],
                policy(max_probes=1.5),
                elapsed_seconds=0.0,
            )

    def test_plan_is_independent_of_input_order(self) -> None:
        candidates = [
            SearchCandidate("coarse-b", 0, 1.0),
            SearchCandidate("coarse-a", 0, 1.0),
        ]
        observations = [
            SearchObservation("coarse-b", 0, 0.8, 9.0),
            SearchObservation("coarse-a", 0, 0.8, 10.0),
        ]

        forward = plan_search(candidates, observations, policy(), elapsed_seconds=1.6)
        reversed_inputs = plan_search(
            list(reversed(candidates)),
            list(reversed(observations)),
            policy(),
            elapsed_seconds=1.6,
        )

        self.assertEqual(forward, reversed_inputs)

    def test_invalid_observation_is_not_selected_or_retried(self) -> None:
        candidates = [
            SearchCandidate("failed", 0, 1.0),
            SearchCandidate("passed", 0, 1.0),
        ]
        observations = [
            SearchObservation("failed", 0, 0.5, None, valid=False),
            SearchObservation("passed", 0, 0.5, 4.0),
        ]

        plan = plan_search(candidates, observations, policy(), elapsed_seconds=1.0)

        self.assertEqual([probe.candidate_id for probe in plan.probes], ["passed"])
        self.assertEqual(plan.promising_candidate_ids, ("passed",))

    def test_search_with_no_eligible_coarse_candidate_stops_explicitly(self) -> None:
        candidates = [SearchCandidate("rejected", 0, 1.0, eligible=False)]

        plan = plan_search(candidates, [], policy(), elapsed_seconds=0.0)

        self.assertEqual(plan.probes, ())
        self.assertEqual(plan.stop_reason, "no_eligible_candidates")

    def test_existing_observations_cannot_exceed_probe_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "observations_exceed_probe_limit"):
            plan_search(
                [SearchCandidate("coarse", 0, 1.0)],
                [
                    SearchObservation("coarse", 0, 0.5, 1.0),
                    SearchObservation("coarse", 1, 0.5, 1.0),
                ],
                policy(max_probes=1),
                elapsed_seconds=1.0,
            )


if __name__ == "__main__":
    unittest.main()
