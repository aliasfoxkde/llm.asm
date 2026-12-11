"""Drive the bounded-search planner through a caller-owned evaluator."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from bounded_search import (
    SearchCandidate,
    SearchObservation,
    SearchPlan,
    SearchPolicy,
    plan_search,
)


@dataclass(frozen=True)
class ProbeOutcome:
    score: float | None
    valid: bool


@dataclass(frozen=True)
class SearchRun:
    observations: tuple[SearchObservation, ...]
    plan: SearchPlan


ProbeEvaluator = Callable[[SearchCandidate, int, float], ProbeOutcome]


def run_search(
    candidates: Sequence[SearchCandidate],
    policy: SearchPolicy,
    evaluate: ProbeEvaluator,
    *,
    clock: Callable[[], float] = time.monotonic,
    elapsed_before_start: float = 0.0,
) -> SearchRun:
    """Run one planner-selected probe at a time within the wall-time budget.

    The evaluator receives its candidate, repeat index and remaining wall-time
    timeout. It owns capability checks, hardware locks, process timeouts and raw
    artifact capture. Returning an invalid outcome records a failed probe and
    excludes that candidate from further selection.
    """
    if not math.isfinite(elapsed_before_start) or elapsed_before_start < 0:
        raise ValueError("elapsed_before_start_must_be_finite_and_nonnegative")
    started = clock() - elapsed_before_start
    observations: list[SearchObservation] = []
    candidates_by_id = {candidate.candidate_id: candidate for candidate in candidates}

    while True:
        elapsed = max(0.0, clock() - started)
        plan = plan_search(candidates, observations, policy, elapsed_seconds=elapsed)
        if not plan.probes:
            return SearchRun(tuple(observations), plan)

        probe = plan.probes[0]
        candidate = candidates_by_id[probe.candidate_id]
        timeout_seconds = max(0.0, policy.budget_seconds - elapsed)
        probe_started = clock()
        outcome = evaluate(candidate, probe.repeat_index, timeout_seconds)
        probe_elapsed = clock() - probe_started
        if probe_elapsed <= 0:
            raise RuntimeError("probe_evaluator_elapsed_time_must_be_positive")
        observations.append(
            SearchObservation(
                candidate_id=probe.candidate_id,
                repeat_index=probe.repeat_index,
                elapsed_seconds=probe_elapsed,
                score=outcome.score,
                valid=outcome.valid,
            )
        )
