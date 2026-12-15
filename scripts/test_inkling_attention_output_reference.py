#!/usr/bin/env python3
"""Tests for synthetic attention-output convolution and block residual wiring."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_attention_output_reference import attention_output_residual_trace

FIXTURE = Path(__file__).parent / "reference/inkling_attention_output_scalar_oracles.json"
C_ORACLE = Path(__file__).parent / "reference/inkling_attention_output_scalar_oracle.c"


def run_case(inputs: dict, block_boundary: bool) -> dict:
    return attention_output_residual_trace(  # type: ignore[no-any-return]
        inputs["residual_stream"],
        inputs["attention_output"],
        inputs["gate_projection"],
        inputs["output_projection_scale"],
        inputs["history"],
        inputs["kernel"],
        block_boundary,
    )


def flatten(trace: dict, prefix: str) -> dict[str, float]:
    values = {}
    for index, value in enumerate(trace["sigmoid_gate"]):
        values[f"{prefix}.gate.{index}"] = value
    for index, value in enumerate(trace["gated_attention"]):
        values[f"{prefix}.gated.{index}"] = value
    for index, value in enumerate(trace["projected_attention"]):
        values[f"{prefix}.projected.{index}"] = value
    conv = trace["post_convolution"]
    for field, short in (
        ("static_convolution", "conv"),
        ("output", "post_conv"),
        ("next_history", "state"),
    ):
        for index, value in enumerate(conv[field]):
            values[f"{prefix}.{short}.{index}"] = value
    for index, value in enumerate(trace["output"]):
        values[f"{prefix}.residual_output.{index}"] = value
    for index in range(2):
        values[f"{prefix}.block_saved.{index}"] = (
            trace["blocks_after"][0][index] if trace["blocks_after"] else 0.0
        )
    return values


class InklingAttentionOutputReferenceTest(unittest.TestCase):
    fixture: Any

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def test_block_boundary_starts_new_residual_stream(self):
        trace = run_case(self.fixture["inputs"], True)
        self.assertEqual(trace["blocks_after"], [self.fixture["inputs"]["residual_stream"]])
        self.assertEqual(trace["output"], trace["post_convolution"]["output"])

    def test_nonboundary_adds_original_residual_stream(self):
        trace = run_case(self.fixture["inputs"], False)
        self.assertEqual(trace["blocks_after"], [])
        expected = [
            a + b
            for a, b in zip(
                self.fixture["inputs"]["residual_stream"],
                trace["post_convolution"]["output"],
                strict=False,
            )
        ]
        self.assertEqual(trace["output"], expected)

    def test_both_branches_match_literal_fixture_and_mutation_rejects(self):
        expected = self.fixture["expected"]
        for prefix, boundary in (("boundary", True), ("residual", False)):
            observed = flatten(run_case(self.fixture["inputs"], boundary), prefix)
            names = [name for name in expected if name.startswith(prefix + ".")]
            self.assertEqual(set(observed), set(names))
            for name in names:
                self.assertAlmostEqual(observed[name], expected[name], delta=1e-12, msg=name)
        changed = copy.deepcopy(expected)
        changed["residual.residual_output.0"] += 0.01
        trace = flatten(run_case(self.fixture["inputs"], False), "residual")
        with self.assertRaises(AssertionError):
            self.assertAlmostEqual(
                trace["residual.residual_output.0"],
                changed["residual.residual_output.0"],
                delta=1e-12,
            )

    def test_independent_compiled_c_trace_matches_fixture(self):
        compiler = shutil.which("cc") or self.fail(
            "C compiler required for independent scalar oracle"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "inkling-attention-output-oracle"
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
        self.assertEqual(set(observed), set(self.fixture["expected"]))
        for name, value in self.fixture["expected"].items():
            self.assertAlmostEqual(observed[name], value, delta=1e-12, msg=name)


if __name__ == "__main__":
    unittest.main()
