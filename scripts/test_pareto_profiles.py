#!/usr/bin/env python3
"""Deterministic multi-metric Pareto frontier and explanation tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pareto_profiles import (
    METRIC_DIRECTIONS,
    ParetoProfileError,
    compare_profiles,
)


def metrics(value: float) -> dict[str, float]:
    return {
        "quality_score": 0.8,
        "aggregate_tokens_per_second": 100 + value,
        "per_session_tokens_per_second": 50 + value,
        "ttft_ms": 100 - value,
        "p95_latency_ms": 500 - value,
        "ram_bytes": 1000 - value,
        "vram_bytes": 2000 - value,
        "transfer_ms": 20 - value,
        "reliability_rate": 0.99,
    }


def candidate_set() -> dict:
    balanced = metrics(1)
    balanced["quality_score"] = 0.95
    fast = metrics(2)
    fast["quality_score"] = 0.8
    dominated = metrics(0)
    dominated["quality_score"] = 0.7
    return {
        "schema": "llm.asm.pareto-candidate-set-v1",
        "candidates": [
            {"candidate_id": "balanced", "metrics": balanced},
            {"candidate_id": "fast", "metrics": fast},
            {"candidate_id": "dominated", "metrics": dominated},
        ],
    }


class ParetoProfileTests(unittest.TestCase):
    def test_complete_metric_vector_removes_dominated_candidate(self) -> None:
        result = compare_profiles(candidate_set())
        self.assertEqual(result["status"], "frontier_only")
        self.assertEqual(
            [item["candidate_id"] for item in result["pareto_frontier"]],
            ["balanced", "fast"],
        )
        self.assertIsNone(result["selected_profile"])

    def test_every_metric_direction_changes_dominance_as_declared(self) -> None:
        base = metrics(1)
        better = dict(base)
        for name, direction in METRIC_DIRECTIONS.items():
            if direction == "max":
                better[name] = (
                    min(1.0, base[name] + 0.01)
                    if name in {"quality_score", "reliability_rate"}
                    else base[name] + 1
                )
            else:
                better[name] = max(0, base[name] - 1)
        result = compare_profiles(
            {
                "schema": "llm.asm.pareto-candidate-set-v1",
                "candidates": [
                    {"candidate_id": "base", "metrics": base},
                    {"candidate_id": "better", "metrics": better},
                ],
            }
        )
        self.assertEqual(
            [row["candidate_id"] for row in result["pareto_frontier"]], ["better"]
        )

    def test_missing_metrics_exclude_candidate_without_imputation(self) -> None:
        incomplete = {
            "candidate_id": "old-throughput-only",
            "metrics": {"aggregate_tokens_per_second": 100},
        }
        result = compare_profiles(
            {
                **candidate_set(),
                "candidates": [*candidate_set()["candidates"], incomplete],
            }
        )
        self.assertEqual(
            result["excluded_incomplete_candidates"],
            [
                {
                    "candidate_id": "old-throughput-only",
                    "missing_metrics": [
                        name
                        for name in METRIC_DIRECTIONS
                        if name != "aggregate_tokens_per_second"
                    ],
                }
            ],
        )

    def test_explicit_weights_produce_explainable_selection(self) -> None:
        weights = {name: 0.0 for name in METRIC_DIRECTIONS}
        weights["aggregate_tokens_per_second"] = 0.7
        weights["quality_score"] = 0.3
        result = compare_profiles(candidate_set(), weights)
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_profile"]["candidate_id"], "fast")
        self.assertAlmostEqual(
            sum(result["selected_profile"]["weighted_contributions"].values()), 0.82
        )
        balanced = next(
            item for item in result["comparisons"] if item["candidate_id"] == "balanced"
        )
        self.assertEqual(
            balanced["relative_to_selected"]["aggregate_tokens_per_second"], -1.0
        )

    def test_weight_sum_and_metric_ranges_are_checked(self) -> None:
        with self.assertRaisesRegex(ParetoProfileError, "must_sum_to_one"):
            compare_profiles(candidate_set(), {"quality_score": 0.5})
        invalid = candidate_set()
        invalid["candidates"][0]["metrics"]["quality_score"] = 2.0
        with self.assertRaisesRegex(ParetoProfileError, "candidate_metric_invalid"):
            compare_profiles(invalid)

    def test_cli_writes_comparison_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = root / "candidates.json"
            weights_path = root / "weights.json"
            output = root / "comparison.json"
            candidates.write_text(json.dumps(candidate_set()), encoding="utf-8")
            weights = {
                name: (1.0 if name == "per_session_tokens_per_second" else 0.0)
                for name in METRIC_DIRECTIONS
            }
            weights_path.write_text(json.dumps(weights), encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/pareto_profiles.py"),
                    "--candidates",
                    str(candidates),
                    "--weights",
                    str(weights_path),
                    "--output",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["selected_profile"]["candidate_id"], "fast")
            self.assertEqual(len(result["comparisons"]), 2)


if __name__ == "__main__":
    unittest.main()
