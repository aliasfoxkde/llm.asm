#!/usr/bin/env python3
"""Deterministic tests for Inkling sigmoid top-k routing and weight normalization."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_moe_reference import sigmoid_topk_trace

FIXTURE = Path(__file__).parent / "reference/inkling_moe_scalar_oracles.json"
C_ORACLE = Path(__file__).parent / "reference/inkling_moe_scalar_oracle.c"


def assert_trace_matches(test: unittest.TestCase, actual: dict, expected: dict) -> None:
    test.assertEqual(set(actual), set(expected))
    for name, expected_value in expected.items():
        if isinstance(expected_value, list):
            test.assertEqual(len(actual[name]), len(expected_value), name)
            for actual_item, expected_item in zip(actual[name], expected_value, strict=False):
                if isinstance(expected_item, int):
                    test.assertEqual(actual_item, expected_item, name)
                else:
                    test.assertAlmostEqual(actual_item, expected_item, delta=1e-12, msg=name)
        else:
            test.assertAlmostEqual(actual[name], expected_value, delta=1e-12, msg=name)


class InklingMoeReferenceTest(unittest.TestCase):
    fixture: Any

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def _trace(self, **overrides) -> dict:
        inputs = dict(self.fixture["inputs"])
        inputs.update(overrides)
        return sigmoid_topk_trace(**inputs)  # type: ignore[no-any-return]

    def test_sigmoid_topk_weights_and_expert_output_match_fixture(self):
        assert_trace_matches(self, self._trace(), self.fixture["expected"])

    def test_configured_scale_zero_or_one_means_no_extra_scale(self):
        no_scale = self._trace(weight_scale=0.0)
        unit_scale = self._trace(weight_scale=1.0)
        self.assertEqual(no_scale["scaled_weights"], no_scale["normalized_weights"])
        self.assertEqual(unit_scale["scaled_weights"], unit_scale["normalized_weights"])

    def test_equal_probability_tie_rejected_without_claiming_order(self):
        with self.assertRaisesRegex(ValueError, "tie order"):
            self._trace(logits=[0.0, 0.0, 1.0, -1.0], selection_bias=[0.0, 0.0, 0.0, 0.0])

    def test_bad_top_k_shapes_and_fixture_mutations_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "top_k"):
            self._trace(top_k=0)
        with self.assertRaisesRegex(ValueError, "finite"):
            self._trace(logits=[0.0, 1.0, float("inf"), 2.0])
        expected = copy.deepcopy(self.fixture["expected"])
        expected["normalized_weights"][0] += 0.01
        with self.assertRaises(AssertionError):
            assert_trace_matches(self, self._trace(), expected)

    def test_fixture_matches_independent_compiled_c_transcription(self):
        compiler = shutil.which("cc") or self.fail(
            "C compiler required for independent scalar oracle"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "inkling-moe-oracle"
            subprocess.run(
                [compiler, "-O2", str(C_ORACLE), "-lm", "-o", str(executable)],
                check=True,
            )
            output = subprocess.run(
                [str(executable)], check=True, capture_output=True, text=True
            ).stdout
        observed = {
            name: float(value) for name, value in (line.split() for line in output.splitlines())
        }
        expected = {}
        for field, value in self.fixture["expected"].items():
            if isinstance(value, list):
                for index, item in enumerate(value):
                    expected[f"{field}.{index}"] = item
            else:
                expected[field] = value
        self.assertEqual(set(observed), set(expected))
        for name, value in expected.items():
            self.assertAlmostEqual(observed[name], value, delta=1e-12, msg=name)


if __name__ == "__main__":
    unittest.main()
