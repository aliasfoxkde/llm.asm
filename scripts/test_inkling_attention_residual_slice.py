#!/usr/bin/env python3
"""Tests for the synthetic Q/K-to-attention-output residual composition."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_attention_residual_slice import STAGE_ORDER, attention_residual_slice

FIXTURE = Path(__file__).parent / "reference/inkling_attention_residual_slice_oracles.json"
C_ORACLE = Path(__file__).parent / "reference/inkling_attention_residual_slice_oracle.c"


def run_case(inputs: dict, block_boundary: bool) -> dict:
    return attention_residual_slice(**inputs, block_boundary=block_boundary)  # type: ignore[no-any-return]


def flatten(trace: dict, prefix: str) -> dict[str, float]:
    values = {}
    q = trace["q_clip"]
    values[f"{prefix}.q.scaled"] = q["scaled_input"][0]
    values[f"{prefix}.q.norm"] = q["norm"]
    values[f"{prefix}.q.clipped"] = q["output"][0]
    for index, clip in enumerate(trace["k_clips"]):
        values[f"{prefix}.k{index}.norm"] = clip["norm"]
        values[f"{prefix}.k{index}.clipped"] = clip["output"][0]
    attention = trace["attention"]
    for field, short in (
        ("raw_qk", "raw"),
        ("relative_scores", "relative"),
        ("relative_scores_after_sink", "relative_sink"),
        ("logits", "logit"),
        ("key_weights", "weight"),
    ):
        for index, value in enumerate(attention[field]):
            values[f"{prefix}.attn.{short}{index}"] = value
    values[f"{prefix}.attn.sink"] = attention["sink_weight"]
    values[f"{prefix}.attn.output"] = attention["output"][0]
    gate = trace["qkv_gate"]
    values[f"{prefix}.gate"] = gate["sigmoid_gate"][0]
    values[f"{prefix}.gated"] = gate["output"][0]
    values[f"{prefix}.projected"] = trace["projected_attention"][0]
    conv = trace["post_convolution"]
    values[f"{prefix}.conv"] = conv["static_convolution"][0]
    values[f"{prefix}.post"] = conv["output"][0]
    for index, value in enumerate(conv["next_history"]):
        values[f"{prefix}.state{index}"] = value
    values[f"{prefix}.output"] = trace["output"][0]
    values[f"{prefix}.block_saved"] = trace["blocks_after"][0][0] if trace["blocks_after"] else 0.0
    return values


class InklingAttentionResidualSliceTest(unittest.TestCase):
    fixture: Any

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def test_both_branches_match_independent_literal_fixture(self):
        self.assertEqual(STAGE_ORDER, self.fixture["stage_order"])
        for prefix, boundary in (("boundary", True), ("residual", False)):
            trace = run_case(self.fixture["inputs"], boundary)
            observed = flatten(trace, prefix)
            names = [name for name in self.fixture["expected"] if name.startswith(prefix + ".")]
            self.assertEqual(set(observed), set(names))
            for name in names:
                self.assertAlmostEqual(
                    observed[name], self.fixture["expected"][name], delta=1e-12, msg=name
                )

    def test_state_and_residual_branch_contract(self):
        inputs = self.fixture["inputs"]
        boundary = run_case(inputs, True)
        residual = run_case(inputs, False)
        self.assertEqual(boundary["blocks_after"], [inputs["residual"]])
        self.assertEqual(boundary["output"], boundary["post_convolution"]["output"])
        self.assertEqual(residual["blocks_after"], [])
        self.assertEqual(
            residual["output"], [inputs["residual"][0] + residual["post_convolution"]["output"][0]]
        )
        self.assertEqual(
            boundary["post_convolution"]["next_history"],
            residual["post_convolution"]["next_history"],
        )

    def test_shape_and_expected_value_mutations_reject(self):
        bad = copy.deepcopy(self.fixture["inputs"])
        bad["key_projections"][0] = [1.0, 2.0]
        with self.assertRaises(ValueError):
            run_case(bad, True)
        changed = self.fixture["expected"]["residual.output"] + 0.01
        actual = flatten(run_case(self.fixture["inputs"], False), "residual")["residual.output"]
        with self.assertRaises(AssertionError):
            self.assertAlmostEqual(actual, changed, delta=1e-12)

    def test_compiled_c_transcription_matches_all_fixture_values(self):
        compiler = shutil.which("cc")
        self.assertIsNotNone(compiler, "C compiler required for independent scalar oracle")
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "attention-residual-oracle"
            subprocess.run([compiler, "-O2", str(C_ORACLE), "-lm", "-o", str(exe)], check=True)  # type: ignore[list-item]
            output = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
        observed = {
            name: float(value) for name, value in (line.split() for line in output.splitlines())
        }
        self.assertEqual(set(observed), set(self.fixture["expected"]))
        for name, expected in self.fixture["expected"].items():
            self.assertAlmostEqual(observed[name], expected, delta=1e-12, msg=name)


if __name__ == "__main__":
    unittest.main()
