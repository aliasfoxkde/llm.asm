#!/usr/bin/env python3
"""Deterministic scalar tests for Inkling causal convolution and state history."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_conv_reference import causal_conv1d_trace

FIXTURE = Path(__file__).parent / "reference/inkling_conv_scalar_oracles.json"
C_ORACLE = Path(__file__).parent / "reference/inkling_conv_scalar_oracle.c"


def assert_trace_matches(test: unittest.TestCase, actual: dict, expected: dict) -> None:
    test.assertEqual(set(actual), set(expected))
    for name, expected_values in expected.items():
        test.assertEqual(len(actual[name]), len(expected_values), name)
        for actual_value, expected_value in zip(actual[name], expected_values, strict=False):
            test.assertAlmostEqual(actual_value, expected_value, delta=1e-12, msg=name)


class InklingConvolutionReferenceTest(unittest.TestCase):
    fixture: Any

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def _run_case(self, case: dict) -> dict:
        return causal_conv1d_trace(  # type: ignore[no-any-return]
            case["history"], case["current"], case["static_kernel"], case["dynamic_taps"]
        )

    def test_static_causal_convolution_and_history_tail(self):
        case = self.fixture["static_case"]
        assert_trace_matches(self, self._run_case(case), case["expected"])

    def test_dynamic_taps_use_current_to_oldest_window_order(self):
        case = self.fixture["dynamic_case"]
        assert_trace_matches(self, self._run_case(case), case["expected"])

    def test_reset_repeat_and_recurrent_history_advance(self):
        case = self.fixture["dynamic_case"]
        first = self._run_case(case)
        self.assertEqual(first, self._run_case(case))
        next_input = dict(case, history=first["next_history"], current=[5.0])
        next_result = self._run_case(next_input)
        self.assertEqual(next_result["joined_history_and_current"], [3.0, 4.0, 5.0])
        self.assertEqual(next_result["next_history"], [4.0, 5.0])
        self.assertEqual(case["history"], [1.0, 2.0])

    def test_invalid_history_and_tap_shapes_fail_closed(self):
        case = self.fixture["static_case"]
        with self.assertRaisesRegex(ValueError, "kernel_width - 1"):
            causal_conv1d_trace([1.0], case["current"], case["static_kernel"])
        with self.assertRaisesRegex(ValueError, "tap count"):
            causal_conv1d_trace(case["history"], case["current"], case["static_kernel"], [1.0])

    def test_fixture_mutations_are_rejected(self):
        case = self.fixture["dynamic_case"]
        expected = copy.deepcopy(case["expected"])
        expected["output"][0] += 0.01
        with self.assertRaises(AssertionError):
            assert_trace_matches(self, self._run_case(case), expected)

    def test_fixture_matches_independent_compiled_c_transcription(self):
        compiler = shutil.which("cc") or self.fail(
            "C compiler required for independent scalar oracle"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "inkling-conv-oracle"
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
        for case_name, prefix in (("static_case", "static"), ("dynamic_case", "dynamic")):
            case = self.fixture[case_name]
            for field, values in case["expected"].items():
                if field == "static_convolution":
                    name = "static"
                elif field == "dynamic_convolution":
                    name = "dynamic"
                elif field == "joined_history_and_current":
                    name = "joined"
                else:
                    name = field
                for index, value in enumerate(values):
                    expected[f"{prefix}.{name}.{index}"] = value
        self.assertEqual(set(observed), set(expected))
        for name, value in expected.items():
            self.assertAlmostEqual(observed[name], value, delta=1e-12, msg=name)


if __name__ == "__main__":
    unittest.main()
