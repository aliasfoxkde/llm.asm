#!/usr/bin/env python3
"""Deterministic scalar tests for Inkling's SITU expert activation."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_situ_reference import situ_trace

FIXTURE = Path(__file__).parent / "reference/inkling_situ_scalar_oracles.json"
C_ORACLE = Path(__file__).parent / "reference/inkling_situ_scalar_oracle.c"


def assert_trace_matches(test: unittest.TestCase, actual: dict, expected: dict) -> None:
    test.assertEqual(set(actual), set(expected))
    for name, expected_values in expected.items():
        test.assertEqual(len(actual[name]), len(expected_values), name)
        for actual_value, expected_value in zip(actual[name], expected_values, strict=False):
            test.assertAlmostEqual(actual_value, expected_value, delta=1e-12, msg=name)


class InklingSituReferenceTest(unittest.TestCase):
    fixture: Any

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def _trace(self, case_name: str) -> dict:
        case = self.fixture[case_name]
        inputs = self.fixture["inputs"]
        return situ_trace(inputs["gate"], inputs["up"], inputs["beta"], case["linear_beta"])  # type: ignore[no-any-return]

    def test_bounded_up_activation_matches_literal_fixture(self):
        case = self.fixture["bounded_up_case"]
        assert_trace_matches(self, self._trace("bounded_up_case"), case["expected"])

    def test_nonpositive_linear_beta_preserves_up_projection(self):
        case = self.fixture["unbounded_up_case"]
        assert_trace_matches(self, self._trace("unbounded_up_case"), case["expected"])

    def test_bad_shapes_parameters_and_fixture_mutation_reject(self):
        with self.assertRaisesRegex(ValueError, "matching nonzero width"):
            situ_trace([1.0], [1.0, 2.0], 1.5, 2.0)
        with self.assertRaisesRegex(ValueError, "beta must be positive"):
            situ_trace([1.0], [1.0], 0.0, 2.0)
        expected = copy.deepcopy(self.fixture["bounded_up_case"]["expected"])
        expected["output"][0] += 0.01
        with self.assertRaises(AssertionError):
            assert_trace_matches(self, self._trace("bounded_up_case"), expected)

    def test_fixtures_match_independent_compiled_c_transcription(self):
        compiler = shutil.which("cc") or self.fail(
            "C compiler required for independent scalar oracle"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "inkling-situ-oracle"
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
        for case_name, prefix in (("bounded_up_case", "bounded"), ("unbounded_up_case", "linear")):
            case = self.fixture[case_name]
            for field, values in case["expected"].items():
                for index, value in enumerate(values):
                    expected[f"{prefix}.{field}.{index}"] = value
        self.assertEqual(set(observed), set(expected))
        for name, value in expected.items():
            self.assertAlmostEqual(observed[name], value, delta=1e-12, msg=name)


if __name__ == "__main__":
    unittest.main()
