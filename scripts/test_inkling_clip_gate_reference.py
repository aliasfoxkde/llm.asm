#!/usr/bin/env python3
"""Deterministic scalar tests for Inkling Q/K clipping and QKV gating."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_clip_gate_reference import clip_vector_trace, qkv_gate_trace

FIXTURE = Path(__file__).parent / "reference/inkling_clip_gate_scalar_oracles.json"
C_ORACLE = Path(__file__).parent / "reference/inkling_clip_gate_scalar_oracle.c"


def run_trace(inputs: dict) -> dict[str, float]:
    values = {}
    for prefix, rows, scales in (
        ("q", inputs["query_rows"], inputs["query_scales"]),
        ("k", inputs["key_rows"], None),
    ):
        for row_index, row in enumerate(rows):
            scale = scales[row_index] if scales is not None else None
            trace = clip_vector_trace(row, inputs["threshold"], scale)
            values[f"{prefix}{row_index}.norm"] = trace["norm"]
            for index, value in enumerate(trace["scaled_input"]):
                values[f"{prefix}{row_index}.norm.scaled.{index}"] = value
            for index, value in enumerate(trace["output"]):
                values[f"{prefix}{row_index}.norm.output.{index}"] = value
    gate = qkv_gate_trace(inputs["attention_output"], inputs["gate_projection"])
    for index, value in enumerate(gate["sigmoid_gate"]):
        values[f"gate.sigmoid.{index}"] = value
    for index, value in enumerate(gate["output"]):
        values[f"gate.output.{index}"] = value
    return values


class InklingClipGateReferenceTest(unittest.TestCase):
    fixture: Any

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def test_clipping_and_qkv_gate_match_literal_fixture(self):
        actual = run_trace(self.fixture["inputs"])
        expected = self.fixture["expected"]
        self.assertEqual(set(actual), set(expected))
        for name, value in expected.items():
            self.assertAlmostEqual(actual[name], value, delta=1e-12, msg=name)

    def test_threshold_scale_and_shape_errors_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "threshold positive"):
            clip_vector_trace([1.0], 0.0)
        with self.assertRaisesRegex(ValueError, "scale width"):
            clip_vector_trace([1.0, 2.0], 1.0, [1.0])
        with self.assertRaisesRegex(ValueError, "matching nonzero width"):
            qkv_gate_trace([1.0], [0.0, 1.0])

    def test_fixture_mutation_is_rejected(self):
        actual = run_trace(self.fixture["inputs"])
        expected = copy.deepcopy(self.fixture["expected"])
        expected["gate.output.1"] += 0.01
        with self.assertRaises(AssertionError):
            self.assertAlmostEqual(actual["gate.output.1"], expected["gate.output.1"], delta=1e-12)

    def test_fixture_matches_independent_compiled_c_transcription(self):
        compiler = shutil.which("cc") or self.fail(
            "C compiler required for independent scalar oracle"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "inkling-clip-gate-oracle"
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
