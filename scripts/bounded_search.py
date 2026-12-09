"""Plan deterministic, hierarchical autotuning probes without running them."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class SearchCandidate:
    candidate_id: str
    stage: int
    estimated_seconds: float
    parent_id: str | None = None
    eligible: bool = True


@dataclass(frozen=True)
class SearchObservation:
    candidate_id: str
    repeat_index: int
    elapsed_seconds: float
    score: float | None
    valid: bool = True


@dataclass(frozen=True)
class SearchPolicy:
    budget_seconds: float
    max_probes: int
    top_k: int
    promising_repeats: int
    minimum_improvement: float
    plateau_patience: int
    near_best_fraction: float


@dataclass(frozen=True)
class SearchProbe:
    candidate_id: str
    repeat_index: int
    estimated_seconds: float
    reason: str


@dataclass(frozen=True)
class SearchPlan:
    probes: tuple[SearchProbe, ...]
    stop_reason: str
    promising_candidate_ids: tuple[str, ...]
    best_candidate_id: str | None
    near_best_candidate_ids: tuple[str, ...]
    elapsed_seconds: float
    remaining_seconds: float


def _finite_nonnegative(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name}_must_be_numeric")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}_must_be_finite_and_nonnegative")


def _finite_positive(value: float, name: str) -> None:
    _finite_nonnegative(value, name)
    if value == 0:
        raise ValueError(f"{name}_must_be_positive")


def _validate(
    candidates: Sequence[SearchCandidate],
    observations: Sequence[SearchObservation],
    policy: SearchPolicy,
    elapsed_seconds: float,
) -> dict[str, SearchCandidate]:
    if not candidates:
        raise ValueError("search_candidates_required")
    _finite_positive(policy.budget_seconds, "budget_seconds")
    probe_limits = (policy.max_probes, policy.top_k)
    if any(
        not isinstance(value, int) or isinstance(value, bool) for value in probe_limits
    ):
        raise TypeError("probe_limit_and_top_k_must_be_positive_integers")
    if policy.max_probes < 1 or policy.top_k < 1:
        raise ValueError("probe_limit_and_top_k_must_be_positive_integers")
    repeated_limits = {
        "promising_repeats": policy.promising_repeats,
        "plateau_patience": policy.plateau_patience,
    }
    if any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in repeated_limits.values()
    ):
        raise TypeError("repeat_and_plateau_limits_must_be_integers")
    if policy.promising_repeats < 2:
        raise ValueError("promising_candidates_require_repeated_measurements")
    if len(observations) > policy.max_probes:
        raise ValueError("observations_exceed_probe_limit")
    _finite_nonnegative(policy.minimum_improvement, "minimum_improvement")
    if policy.minimum_improvement >= 1:
        raise ValueError("minimum_improvement_must_be_between_zero_and_one")
    if policy.plateau_patience < 2:
        raise ValueError("plateau_patience_must_avoid_single_flat_stage_stop")
    _finite_nonnegative(policy.near_best_fraction, "near_best_fraction")
    if policy.near_best_fraction >= 1:
        raise ValueError("near_best_fraction_must_be_between_zero_and_one")
    _finite_nonnegative(elapsed_seconds, "elapsed_seconds")

    by_id: dict[str, SearchCandidate] = {}
    for candidate in candidates:
        if not isinstance(candidate.candidate_id, str) or not candidate.candidate_id:
            raise ValueError("candidate_id_required")
        if candidate.candidate_id in by_id:
            raise ValueError("candidate_ids_must_be_unique")
        if candidate.parent_id is not None and not isinstance(candidate.parent_id, str):
            raise TypeError("candidate_parent_id_must_be_string_or_none")
        if (
            not isinstance(candidate.stage, int)
            or isinstance(candidate.stage, bool)
            or candidate.stage < 0
        ):
            raise ValueError("candidate_stage_must_be_nonnegative_integer")
        _finite_positive(candidate.estimated_seconds, "candidate_estimate")
        if not isinstance(candidate.eligible, bool):
            raise TypeError("candidate_eligibility_must_be_boolean")
        by_id[candidate.candidate_id] = candidate

    stages = sorted({candidate.stage for candidate in candidates})
    if stages[0] != 0 or stages != list(range(stages[-1] + 1)):
        raise ValueError("candidate_stages_must_be_contiguous_from_zero")
    for candidate in candidates:
        if candidate.stage == 0:
            if candidate.parent_id is not None:
                raise ValueError("coarse_candidate_cannot_have_parent")
        else:
            parent = by_id.get(candidate.parent_id or "")
            if parent is None or parent.stage != candidate.stage - 1:
                raise ValueError("refinement_candidate_requires_previous_stage_parent")

    seen_repeats: set[tuple[str, int]] = set()
    repeats_by_candidate: dict[str, list[int]] = {}
    for observation in observations:
        if not isinstance(observation.candidate_id, str):
            raise TypeError("observation_candidate_id_must_be_string")
        observation_candidate = by_id.get(observation.candidate_id)
        if observation_candidate is None:
            raise ValueError("observation_candidate_unknown")
        if (
            not isinstance(observation.repeat_index, int)
            or isinstance(observation.repeat_index, bool)
            or observation.repeat_index < 0
        ):
            raise ValueError("repeat_index_must_be_nonnegative_integer")
        if observation.repeat_index >= policy.promising_repeats:
            raise ValueError("observation_repeat_exceeds_policy_limit")
        key = (observation.candidate_id, observation.repeat_index)
        if key in seen_repeats:
            raise ValueError("duplicate_candidate_repeat_observation")
        seen_repeats.add(key)
        _finite_nonnegative(observation.elapsed_seconds, "observation_elapsed_seconds")
        if observation.elapsed_seconds == 0:
            raise ValueError("observation_elapsed_seconds_must_be_positive")
        if not isinstance(observation.valid, bool):
            raise TypeError("observation_valid_must_be_boolean")
        if observation.valid:
            if observation.score is None:
                raise ValueError("valid_observation_score_required")
            _finite_nonnegative(observation.score, "observation_score")
        elif observation.score is not None:
            raise ValueError("invalid_observation_cannot_have_score")
        repeats_by_candidate.setdefault(observation.candidate_id, []).append(
            observation.repeat_index
        )
    for repeat_indices in repeats_by_candidate.values():
        if sorted(repeat_indices) != list(range(len(repeat_indices))):
            raise ValueError("candidate_repeat_indices_must_be_contiguous")
    return by_id


def _scores(
    candidates: dict[str, SearchCandidate],
    observations: Sequence[SearchObservation],
) -> tuple[dict[str, float], set[str]]:
    values: dict[str, list[float]] = {}
    failed: set[str] = set()
    for observation in observations:
        if not observation.valid:
            failed.add(observation.candidate_id)
        elif observation.score is not None:
            values.setdefault(observation.candidate_id, []).append(observation.score)
    scores = {
        candidate_id: float(median(candidate_scores))
        for candidate_id, candidate_scores in values.items()
        if candidate_id not in failed and candidates[candidate_id].eligible
    }
    return scores, failed


def _result(
    candidates: dict[str, SearchCandidate],
    observations: Sequence[SearchObservation],
    policy: SearchPolicy,
    elapsed_seconds: float,
    probes: list[SearchProbe],
    stop_reason: str,
    promising: Sequence[str] = (),
) -> SearchPlan:
    scores, _ = _scores(candidates, observations)
    best_id = min(scores, key=lambda item: (-scores[item], item)) if scores else None
    near_best: tuple[str, ...] = ()
    if best_id is not None:
        threshold = scores[best_id] * (1 - policy.near_best_fraction)
        near_best = tuple(
            sorted(
                (
                    candidate_id
                    for candidate_id, score in scores.items()
                    if score >= threshold
                ),
                key=lambda item: (-scores[item], item),
            )
        )
    reserved = sum(probe.estimated_seconds for probe in probes)
    remaining = max(0.0, policy.budget_seconds - elapsed_seconds - reserved)
    return SearchPlan(
        tuple(probes),
        stop_reason,
        tuple(promising),
        best_id,
        near_best,
        elapsed_seconds,
        remaining,
    )


def plan_search(
    candidates: Sequence[SearchCandidate],
    observations: Sequence[SearchObservation],
    policy: SearchPolicy,
    *,
    elapsed_seconds: float,
) -> SearchPlan:
    """Return the next safe batch of probes for a caller-owned evaluator.

    Candidate eligibility must come from capability and quality preflight before
    calling this function. The planner is pure: it never launches work or holds
    hardware locks. Call again with new observations after each planned batch.
    """
    by_id = _validate(candidates, observations, policy, elapsed_seconds)
    scores, failed = _scores(by_id, observations)
    observation_map: dict[str, list[SearchObservation]] = {}
    for observation in observations:
        observation_map.setdefault(observation.candidate_id, []).append(observation)
    stage_best_scores: list[float] = []
    promising: tuple[str, ...] = ()
    flat_stages = 0
    total_scheduled = len(observations)

    for stage in range(max(item.stage for item in candidates) + 1):
        if stage == 0:
            active = sorted(
                (
                    item.candidate_id
                    for item in candidates
                    if item.stage == 0 and item.eligible
                ),
            )
        else:
            active = sorted(
                (
                    item.candidate_id
                    for item in candidates
                    if item.stage == stage
                    and item.eligible
                    and item.parent_id in promising
                ),
            )
        if not active:
            if stage == 0:
                return _result(
                    by_id,
                    observations,
                    policy,
                    elapsed_seconds,
                    [],
                    "no_eligible_candidates",
                    (),
                )
            continue

        def reserve(
            requested: list[tuple[str, int, str]],
            promising_ids: tuple[str, ...],
        ) -> SearchPlan | None:
            nonlocal total_scheduled
            probes: list[SearchProbe] = []
            reserved = 0.0
            for candidate_id, repeat_index, reason in requested:
                if total_scheduled >= policy.max_probes:
                    stop = "probe_limit"
                    break
                candidate = by_id[candidate_id]
                remaining = policy.budget_seconds - elapsed_seconds - reserved
                if candidate.estimated_seconds > remaining:
                    stop = "budget_exhausted"
                    break
                probes.append(
                    SearchProbe(
                        candidate_id,
                        repeat_index,
                        candidate.estimated_seconds,
                        reason,
                    )
                )
                reserved += candidate.estimated_seconds
                total_scheduled += 1
            else:
                stop = "continue"
            if probes:
                return _result(
                    by_id,
                    observations,
                    policy,
                    elapsed_seconds,
                    probes,
                    stop,
                    promising_ids,
                )
            if stop != "continue":
                return _result(
                    by_id,
                    observations,
                    policy,
                    elapsed_seconds,
                    probes,
                    stop,
                    promising_ids,
                )
            return None

        initial = [
            (candidate_id, 0, "coarse")
            if stage == 0
            else (candidate_id, 0, "refinement")
            for candidate_id in active
            if candidate_id not in observation_map and candidate_id not in failed
        ]
        planned = reserve(initial, promising)
        if planned is not None:
            return planned

        measured = [candidate_id for candidate_id in active if candidate_id in scores]
        promising = tuple(
            sorted(
                measured,
                key=lambda item: (-scores[item], item),
            )[: policy.top_k]
        )
        repeats = [
            (
                candidate_id,
                len(observation_map.get(candidate_id, [])),
                "promising_repeat",
            )
            for candidate_id in promising
            if len(observation_map.get(candidate_id, [])) < policy.promising_repeats
            and candidate_id not in failed
        ]
        planned = reserve(repeats, promising)
        if planned is not None:
            return planned

        if not promising:
            return _result(
                by_id,
                observations,
                policy,
                elapsed_seconds,
                [],
                "no_eligible_candidates",
                (),
            )
        stage_best = max(scores[candidate_id] for candidate_id in promising)
        stage_best_scores.append(stage_best)
        if len(stage_best_scores) > 1:
            previous_best = max(stage_best_scores[:-1])
            improvement = (
                math.inf
                if previous_best == 0 and stage_best > 0
                else 0.0
                if previous_best == 0
                else stage_best / previous_best - 1
            )
            flat_stages = (
                flat_stages + 1 if improvement < policy.minimum_improvement else 0
            )
            if flat_stages >= policy.plateau_patience:
                return _result(
                    by_id,
                    observations,
                    policy,
                    elapsed_seconds,
                    [],
                    "plateau",
                    promising,
                )

    reason = (
        "budget_exhausted" if elapsed_seconds >= policy.budget_seconds else "complete"
    )
    return _result(by_id, observations, policy, elapsed_seconds, [], reason, promising)
