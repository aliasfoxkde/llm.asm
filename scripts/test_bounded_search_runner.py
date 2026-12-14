#!/usr/bin/env python3
"""Behavioral tests for the bounded-search evaluator loop."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bounded_search import SearchCandidate, SearchPolicy  # noqa: E402
from bounded_search_runner import ProbeOutcome, run_search  # noqa: E402


class BoundedSearchRunnerTests(unittest.TestCase):
    def test_runner_replays_coarse_repeat_refinement_and_alternatives(self) -> None:
        candidates = [
            SearchCandidate("coarse-a", 0, 1.0),
            SearchCandidate("coarse-b", 0, 1.0),
            SearchCandidate("fine-a", 1, 1.0, parent_id="coarse-a"),
            SearchCandidate("fine-b", 1, 1.0, parent_id="coarse-b"),
        ]
        policy = SearchPolicy(30.0, 20, 1, 2, 0.02, 2, 0.05)
        now = [0.0]
        seen: list[tuple[str, int, float]] = []
        scores = {"coarse-a": 10.0, "coarse-b": 9.0, "fine-a": 10.5}

        def evaluate(
            candidate: SearchCandidate, repeat_index: int, timeout_seconds: float
        ) -> ProbeOutcome:
            seen.append((candidate.candidate_id, repeat_index, timeout_seconds))
            now[0] += 1.0
            return ProbeOutcome(scores[candidate.candidate_id], valid=True)

        result = run_search(candidates, policy, evaluate, clock=lambda: now[0])

        self.assertEqual(
            [(candidate_id, repeat) for candidate_id, repeat, _ in seen],
            [
                ("coarse-a", 0),
                ("coarse-b", 0),
                ("coarse-a", 1),
                ("fine-a", 0),
                ("fine-a", 1),
            ],
        )
        self.assertTrue(all(timeout > 0 for _, _, timeout in seen))
        self.assertEqual(result.plan.stop_reason, "complete")
        self.assertEqual(result.plan.best_candidate_id, "fine-a")
        self.assertEqual(result.plan.near_best_candidate_ids, ("fine-a", "coarse-a"))
        self.assertEqual(len(result.observations), 5)

    def test_runner_stops_before_estimated_probes_exceed_time_budget(self) -> None:
        candidates = [
            SearchCandidate("coarse-a", 0, 1.0),
            SearchCandidate("coarse-b", 0, 1.0),
        ]
        policy = SearchPolicy(2.5, 20, 1, 2, 0.02, 2, 0.05)
        now = [0.0]
        calls: list[str] = []

        def evaluate(
            candidate: SearchCandidate, repeat_index: int, timeout_seconds: float
        ) -> ProbeOutcome:
            calls.append(candidate.candidate_id)
            now[0] += 1.0
            return ProbeOutcome(1.0, valid=True)

        result = run_search(candidates, policy, evaluate, clock=lambda: now[0])

        self.assertEqual(calls, ["coarse-a", "coarse-b"])
        self.assertEqual(result.plan.stop_reason, "budget_exhausted")
        self.assertEqual(len(result.observations), 2)

    def test_failed_candidate_is_not_retried(self) -> None:
        candidates = [
            SearchCandidate("failed", 0, 1.0),
            SearchCandidate("passed", 0, 1.0),
        ]
        policy = SearchPolicy(10.0, 20, 1, 2, 0.02, 2, 0.05)
        now = [0.0]
        calls: list[str] = []

        def evaluate(
            candidate: SearchCandidate, repeat_index: int, timeout_seconds: float
        ) -> ProbeOutcome:
            calls.append(candidate.candidate_id)
            now[0] += 1.0
            if candidate.candidate_id == "failed":
                return ProbeOutcome(None, valid=False)
            return ProbeOutcome(1.0, valid=True)

        result = run_search(candidates, policy, evaluate, clock=lambda: now[0])

        self.assertEqual(calls, ["failed", "passed", "passed"])
        self.assertEqual(result.plan.stop_reason, "complete")
        self.assertEqual([item.candidate_id for item in result.observations], calls)

    def test_preflight_time_is_counted_before_first_probe(self) -> None:
        candidates = [SearchCandidate("coarse", 0, 1.0)]
        policy = SearchPolicy(2.5, 10, 1, 2, 0.02, 2, 0.05)
        calls: list[str] = []

        def evaluate(
            candidate: SearchCandidate, repeat_index: int, timeout_seconds: float
        ) -> ProbeOutcome:
            calls.append(candidate.candidate_id)
            return ProbeOutcome(1.0, valid=True)

        result = run_search(
            candidates,
            policy,
            evaluate,
            clock=lambda: 10.0,
            elapsed_before_start=2.0,
        )

        self.assertEqual(calls, [])
        self.assertEqual(result.plan.stop_reason, "budget_exhausted")
        self.assertEqual(result.plan.elapsed_seconds, 2.0)


if __name__ == "__main__":
    unittest.main()
