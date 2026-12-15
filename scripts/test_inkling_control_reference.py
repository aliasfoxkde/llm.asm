#!/usr/bin/env python3
"""Deterministic tests for Inkling pass-message and controller equations."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from inkling_control_reference import (
    controller,
    controller_trace,
    depth_message,
    depth_message_trace,
    pass_seed,
    previous_pass_bank,
)

FIXTURE = Path(__file__).parent / "reference/inkling_operator_scalar_oracles.json"


def assert_trace_matches(test: unittest.TestCase, actual: dict, expected: dict) -> None:
    test.assertEqual(set(actual), set(expected))
    for name, expected_value in expected.items():
        if (
            isinstance(expected_value, list)
            and expected_value
            and isinstance(expected_value[0], list)
        ):
            test.assertEqual(len(actual[name]), len(expected_value))
            for actual_row, expected_row in zip(actual[name], expected_value, strict=False):
                test.assertEqual(len(actual_row), len(expected_row))
                for actual_value, expected_scalar in zip(actual_row, expected_row, strict=False):
                    test.assertAlmostEqual(actual_value, expected_scalar, delta=1e-12, msg=name)
        elif isinstance(expected_value, list):
            test.assertEqual(len(actual[name]), len(expected_value))
            for actual_value, expected_scalar in zip(actual[name], expected_value, strict=False):
                test.assertAlmostEqual(actual_value, expected_scalar, delta=1e-12, msg=name)
        else:
            test.assertAlmostEqual(actual[name], expected_value, delta=1e-12, msg=name)


class InklingControlReferenceTest(unittest.TestCase):
    def test_each_pass_restarts_from_saved_prelude_output(self) -> None:
        prelude = [1.25, -0.5, 3.0]
        seeds = [pass_seed(prelude, index, 3) for index in range(3)]
        self.assertEqual(seeds, [prelude, prelude, prelude])
        self.assertIsNot(seeds[0], seeds[1])

    def test_previous_pass_bank_skips_first_core_block_and_keeps_output(self) -> None:
        bank, output = previous_pass_bank([[1, 2], [3, 4], [5, 6]], [7, 8])
        self.assertEqual(bank, [[3, 4], [5, 6]])
        self.assertEqual(output, [7, 8])

    def test_depth_message_matches_fixed_attention_vector(self) -> None:
        result = depth_message([[1.0, 0.0], [0.0, 1.0]], [1.0, 0.0])
        self.assertAlmostEqual(result[0], 1.0338716448657128, places=14)
        self.assertAlmostEqual(result[1], 0.38034050329594093, places=14)

    def test_rank_gate_controller_matches_fixed_vector(self) -> None:
        result = controller(
            [1.0, -1.0],
            [0.5, 2.0],
            [[0.2, -0.1, 0.3, 0.4]],
            [[0.5], [-0.25]],
            [[0.1], [0.2]],
        )
        self.assertAlmostEqual(result[0], 1.1265726461736458, places=14)
        self.assertAlmostEqual(result[1], -1.278993950434046, places=14)

    def test_controller_intermediates_match_source_pinned_scalar_fixture(self) -> None:
        fixture = json.loads(FIXTURE.read_text())["controller"]
        actual = controller_trace(
            fixture["cur"],
            fixture["message"],
            fixture["down"],
            fixture["gain_projection"],
            fixture["forget_projection"],
            fixture["epsilon"],
        )
        assert_trace_matches(self, actual, fixture["expected"])

    def test_residual_mix_intermediates_match_source_pinned_scalar_fixture(self) -> None:
        fixture = json.loads(FIXTURE.read_text())["residual_mix"]
        actual = depth_message_trace(fixture["states"], fixture["query"])
        assert_trace_matches(self, actual, fixture["expected"])

    def test_operator_fixture_mutations_are_rejected(self) -> None:
        fixture = json.loads(FIXTURE.read_text())
        controller_data = fixture["controller"]
        actual_controller = controller_trace(
            controller_data["cur"],
            controller_data["message"],
            controller_data["down"],
            controller_data["gain_projection"],
            controller_data["forget_projection"],
            controller_data["epsilon"],
        )
        mutated = copy.deepcopy(controller_data["expected"])
        mutated["forget"][0] += 0.01
        with self.assertRaises(AssertionError):
            assert_trace_matches(self, actual_controller, mutated)

        mix_data = fixture["residual_mix"]
        actual_mix = depth_message_trace(mix_data["states"], mix_data["query"])
        mutated = copy.deepcopy(mix_data["expected"])
        mutated["weights"][1] += 0.01
        with self.assertRaises(AssertionError):
            assert_trace_matches(self, actual_mix, mutated)

    def test_literal_fixture_matches_independent_compiled_c_transcription(self) -> None:
        compiler = shutil.which("cc")
        self.assertIsNotNone(compiler, "C compiler required for independent scalar oracle")
        source = Path(__file__).parent / "reference/inkling_operator_scalar_oracle.c"
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "inkling-operator-oracle"
            subprocess.run([compiler, "-O2", str(source), "-lm", "-o", str(executable)], check=True)  # type: ignore[list-item]
            output = subprocess.run(
                [str(executable)], check=True, capture_output=True, text=True
            ).stdout
        observed = {
            name: float(value) for name, value in (line.split() for line in output.splitlines())
        }
        fixture = json.loads(FIXTURE.read_text())
        expected = {}
        for op_name in ("controller", "residual_mix"):
            for key, value in fixture[op_name]["expected"].items():
                if isinstance(value, list) and value and isinstance(value[0], list):
                    for row_index, row in enumerate(value):
                        for item_index, item in enumerate(row):
                            prefix = "normalized_state" if op_name == "residual_mix" else key
                            if op_name == "residual_mix":
                                expected[f"mix.{prefix}{row_index}.{item_index}"] = item
                elif isinstance(value, list):
                    for index, item in enumerate(value):
                        name = {"weights": "weight", "scores": "score"}.get(key, key)
                        prefix = "controller" if op_name == "controller" else "mix"
                        if key == "hidden":
                            expected["controller.hidden"] = item
                        else:
                            expected[f"{prefix}.{name}.{index}"] = item
                else:
                    expected[f"controller.{key}"] = value
        self.assertEqual(set(observed), set(expected))
        for name, value in expected.items():
            self.assertAlmostEqual(observed[name], value, delta=1e-12, msg=name)

    def test_bad_shapes_and_pass_indices_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "pass index"):
            pass_seed([1.0], 3, 3)
        with self.assertRaisesRegex(ValueError, "same nonzero width"):
            depth_message([[1.0]], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "matrix dimensions"):
            controller([1.0], [2.0], [[1.0]], [[1.0]], [[1.0]])


if __name__ == "__main__":
    unittest.main()
