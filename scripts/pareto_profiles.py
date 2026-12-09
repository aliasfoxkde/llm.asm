#!/usr/bin/env python3
"""Build an explainable Pareto frontier from complete measured profiles."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "llm.asm.pareto-candidate-set-v1"
METRIC_DIRECTIONS = {
    "quality_score": "max",
    "aggregate_tokens_per_second": "max",
    "per_session_tokens_per_second": "max",
    "ttft_ms": "min",
    "p95_latency_ms": "min",
    "ram_bytes": "min",
    "vram_bytes": "min",
    "transfer_ms": "min",
    "reliability_rate": "max",
}


class ParetoProfileError(ValueError):
    """Raised when candidate measurements or preference weights are invalid."""


def _load_candidates(
    document: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if document.get("schema") != SCHEMA:
        raise ParetoProfileError("candidate_set_schema_invalid")
    candidates = document.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ParetoProfileError("candidate_list_required")
    seen: set[str] = set()
    complete: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ParetoProfileError("candidate_must_be_object")
        candidate_id = candidate.get("candidate_id")
        metrics = candidate.get("metrics")
        if (
            not isinstance(candidate_id, str)
            or not candidate_id
            or candidate_id in seen
        ):
            raise ParetoProfileError("candidate_id_invalid_or_duplicate")
        seen.add(candidate_id)
        if not isinstance(metrics, dict):
            raise ParetoProfileError("candidate_metrics_must_be_object")
        missing = [
            name
            for name in METRIC_DIRECTIONS
            if name not in metrics or metrics[name] is None
        ]
        invalid = [
            name
            for name, value in metrics.items()
            if name in METRIC_DIRECTIONS
            and value is not None
            and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (name in {"quality_score", "reliability_rate"} and value > 1)
            )
        ]
        unsupported = sorted(set(metrics) - set(METRIC_DIRECTIONS))
        if unsupported:
            raise ParetoProfileError(
                "candidate_metric_unsupported:" + ",".join(unsupported)
            )
        if invalid:
            raise ParetoProfileError("candidate_metric_invalid:" + ",".join(invalid))
        if missing:
            excluded.append({"candidate_id": candidate_id, "missing_metrics": missing})
            continue
        complete.append(
            {
                **candidate,
                "metrics": {key: float(metrics[key]) for key in METRIC_DIRECTIONS},
            }
        )
    return complete, excluded


def _dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    no_worse = True
    strictly_better = False
    for name, direction in METRIC_DIRECTIONS.items():
        left_value = left["metrics"][name]
        right_value = right["metrics"][name]
        if direction == "max":
            no_worse &= left_value >= right_value
            strictly_better |= left_value > right_value
        else:
            no_worse &= left_value <= right_value
            strictly_better |= left_value < right_value
    return no_worse and strictly_better


def _validated_weights(weights: dict[str, Any] | None) -> dict[str, float] | None:
    if weights is None:
        return None
    if not isinstance(weights, dict) or set(weights) - set(METRIC_DIRECTIONS):
        raise ParetoProfileError("objective_weights_invalid")
    expanded: dict[str, float] = {}
    for name in METRIC_DIRECTIONS:
        value = weights.get(name, 0.0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ParetoProfileError("objective_weight_invalid:" + name)
        expanded[name] = float(value)
    if not math.isclose(sum(expanded.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ParetoProfileError("objective_weights_must_sum_to_one")
    if not any(value > 0 for value in expanded.values()):
        raise ParetoProfileError("objective_weight_required")
    return expanded


def compare_profiles(
    document: dict[str, Any], weights: dict[str, Any] | None = None
) -> dict[str, Any]:
    complete, excluded = _load_candidates(document)
    objective_weights = _validated_weights(weights)
    frontier = [
        candidate
        for candidate in complete
        if not any(
            other is not candidate and _dominates(other, candidate)
            for other in complete
        )
    ]
    frontier.sort(key=lambda item: item["candidate_id"])
    selected_id: str | None = None
    ranked: list[dict[str, Any]] = []
    if objective_weights is not None and frontier:
        ranges = {
            name: (
                min(item["metrics"][name] for item in complete),
                max(item["metrics"][name] for item in complete),
            )
            for name in METRIC_DIRECTIONS
        }
        for item in frontier:
            normalized: dict[str, float] = {}
            contributions: dict[str, float] = {}
            for name, direction in METRIC_DIRECTIONS.items():
                low, high = ranges[name]
                value = item["metrics"][name]
                score = (
                    1.0
                    if high == low
                    else (
                        (value - low) / (high - low)
                        if direction == "max"
                        else (high - value) / (high - low)
                    )
                )
                normalized[name] = score
                contributions[name] = score * objective_weights[name]
            ranked.append(
                {
                    **item,
                    "normalized_metrics": normalized,
                    "weighted_contributions": contributions,
                    "weighted_score": sum(contributions.values()),
                }
            )
        ranked.sort(key=lambda item: (-item["weighted_score"], item["candidate_id"]))
        selected_id = ranked[0]["candidate_id"]
    selected = next(
        (item for item in ranked if item["candidate_id"] == selected_id), None
    )
    comparisons = []
    for candidate in ranked if ranked else frontier:
        comparisons.append(
            {
                "candidate_id": candidate["candidate_id"],
                "metrics": candidate["metrics"],
                "weighted_score": candidate.get("weighted_score"),
                "relative_to_selected": {
                    name: candidate["metrics"][name] - selected["metrics"][name]
                    if selected is not None
                    else None
                    for name in METRIC_DIRECTIONS
                },
            }
        )
    return {
        "schema": "llm.asm.pareto-profile-comparison-v1",
        "status": "selected"
        if selected
        else ("frontier_only" if frontier else "no_complete_candidates"),
        "metric_directions": METRIC_DIRECTIONS,
        "objective_weights": objective_weights,
        "selection_method": "weighted mean of per-dataset min-max normalized metrics; weights are explicit; candidate-set dependent",
        "pareto_frontier": frontier,
        "ranked_frontier": ranked,
        "selected_profile": selected,
        "comparisons": comparisons,
        "excluded_incomplete_candidates": excluded,
        "limitations": [
            "Missing metrics exclude a candidate from the frontier; no metric is inferred from another dimension.",
            "The current repository has no real candidate set with measured values for every declared metric.",
            "Quality and reliability are supplied measurements, not inferred from token parity or repeat count.",
            "Weighted scores use normalization over this candidate set and are not comparable across sets.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument(
        "--weights",
        type=Path,
        help="optional JSON object of metric weights summing to one",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        document = json.loads(args.candidates.read_text(encoding="utf-8"))
        weights = (
            json.loads(args.weights.read_text(encoding="utf-8"))
            if args.weights
            else None
        )
        result = compare_profiles(document, weights)
    except (OSError, json.JSONDecodeError, ParetoProfileError) as exc:
        print(
            json.dumps({"status": "error", "reason": str(exc)}, sort_keys=True),
            file=sys.stderr,
        )
        return 2
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        sys.stdout.write(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
