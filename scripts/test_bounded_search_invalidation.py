#!/usr/bin/env python3
"""Table-driven selective invalidation boundary tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from bounded_search_invalidation import (
    DIMENSIONS,
    TEST_DEPENDENCIES,
    DependencySnapshotError,
    compare_snapshots,
    load_snapshot,
)


def snapshot(value: str = "baseline") -> dict:
    return {
        "schema": "llm.asm.bounded-search-dependencies-v1",
        "dimensions": {
            key: ("a" * 40 if key == "source_commit" else "a" * 64)
            for key in DIMENSIONS
        },
    }


class BoundedSearchInvalidationTests(unittest.TestCase):
    def test_each_dimension_invalidates_only_declared_dependents(self) -> None:
        baseline = snapshot()
        expected_by_dimension = {
            dimension: [
                test_id
                for test_id, dependencies in TEST_DEPENDENCIES.items()
                if dimension in dependencies
            ]
            for dimension in DIMENSIONS
        }
        for dimension, expected in expected_by_dimension.items():
            with self.subTest(dimension=dimension):
                current = json.loads(json.dumps(baseline))
                current["dimensions"][dimension] = "b" * (
                    40 if dimension == "source_commit" else 64
                )
                result = compare_snapshots(baseline, current)
                self.assertEqual(set(result["rerun"]), set(expected))
                self.assertEqual(
                    set(result["reusable"]), set(TEST_DEPENDENCIES) - set(expected)
                )

    def test_driver_and_gpu_topology_do_not_invalidate_cpu_searches(self) -> None:
        baseline = snapshot()
        for dimension in (
            "driver_sha256",
            "gpu_topology_sha256",
            "gpu_identity_sha256",
        ):
            current = json.loads(json.dumps(baseline))
            current["dimensions"][dimension] = "b" * 64
            result = compare_snapshots(baseline, current)
            self.assertEqual(
                set(result["rerun"]), {"gpu_model_inference", "gpu_table_lookup"}
            )
            self.assertIn("cpu_model_inference", result["reusable"])
            self.assertIn("cpu_table_lookup", result["reusable"])

    def test_table_change_does_not_invalidate_model_inference(self) -> None:
        baseline = snapshot()
        current = json.loads(json.dumps(baseline))
        current["dimensions"]["table_sha256"] = "b" * 64
        result = compare_snapshots(baseline, current)
        self.assertEqual(set(result["rerun"]), {"cpu_table_lookup", "gpu_table_lookup"})

    def test_model_quant_and_adapter_change_invalidate_both_model_backends(
        self,
    ) -> None:
        baseline = snapshot()
        for dimension in ("model_quantization_sha256", "adapter_sha256"):
            current = json.loads(json.dumps(baseline))
            current["dimensions"][dimension] = "b" * 64
            result = compare_snapshots(baseline, current)
            self.assertEqual(
                set(result["rerun"]), {"cpu_model_inference", "gpu_model_inference"}
            )

    def test_unknown_dependency_fails_closed_only_for_dependent_tests(self) -> None:
        baseline = snapshot()
        current = json.loads(json.dumps(baseline))
        current["dimensions"]["driver_sha256"] = None
        result = compare_snapshots(baseline, current)
        self.assertEqual(
            set(result["rerun"]), {"gpu_model_inference", "gpu_table_lookup"}
        )
        self.assertTrue(
            all(
                item["reason"] == "dependency_unknown"
                for item in result["rerun"].values()
            )
        )

    def test_malformed_dimensions_are_rejected(self) -> None:
        malformed = snapshot()
        del malformed["dimensions"]["driver_sha256"]
        with self.assertRaisesRegex(DependencySnapshotError, "dimensions_invalid"):
            compare_snapshots(malformed, snapshot())

    def test_cli_reads_snapshots_and_writes_replayable_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old_path, current_path, output = (
                root / "old.json",
                root / "current.json",
                root / "result.json",
            )
            old_path.write_text(json.dumps(snapshot()), encoding="utf-8")
            current = snapshot()
            current["dimensions"]["driver_sha256"] = "b" * 64
            current_path.write_text(json.dumps(current), encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/bounded_search_invalidation.py"),
                    "--previous",
                    str(old_path),
                    "--current",
                    str(current_path),
                    "--output",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                set(result["rerun"]), {"gpu_model_inference", "gpu_table_lookup"}
            )
            self.assertEqual(load_snapshot(old_path), snapshot())


if __name__ == "__main__":
    unittest.main()
