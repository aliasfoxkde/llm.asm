#!/usr/bin/env python3
"""Composition test for source-ordered scalar Inkling operator primitives."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_operator_slice import run_synthetic_operator_slice

FIXTURE = Path(__file__).parent / "reference/inkling_operator_slice.json"
C_ORACLE = Path(__file__).parent / "reference/inkling_operator_slice_oracle.c"


def flatten_trace(trace: dict) -> dict[str, float]:
    flat = {}
    for prefix, field in (("mix", "residual_mix"), ("controller", "controller")):
        for index, value in enumerate(trace[field]["output"]):
            flat[f"{prefix}.output.{index}"] = value
    convolution = trace["convolution_state"]
    for field, short in (
        ("output", "output"),
        ("static_convolution", "static"),
        ("dynamic_convolution", "dynamic"),
        ("next_history", "next_history"),
    ):
        for index, value in enumerate(convolution[field]):
            flat[f"conv.{short}.{index}"] = value
    attention = trace["attention"]
    for field, short in (
        ("logits", "logit"),
        ("relative_scores", "relative"),
        ("key_weights", "weight"),
        ("output", "output"),
    ):
        for index, value in enumerate(attention[field]):
            flat[f"attention.{short}.{index}"] = value
    flat["attention.sink_weight"] = attention["sink_weight"]
    router = trace["router"]
    for index, value in enumerate(router["router_logits"]):
        flat[f"router.logit.{index}"] = value
    for field, short in (
        ("probabilities", "probability"),
        ("selection_scores", "selection_score"),
        ("selected_experts", "selected"),
        ("scaled_weights", "weight"),
    ):
        for index, value in enumerate(router[field]):
            flat[f"router.{short}.{index}"] = value
    for rank, expert in enumerate(router["selected_experts"]):
        for index, value in enumerate(trace["selected_situ"][str(expert)]["output"]):
            flat[f"situ.selected{rank}.output.{index}"] = value
    for index, value in enumerate(trace["aggregate"]):
        flat[f"aggregate.{index}"] = value
    return flat


class InklingOperatorSliceTest(unittest.TestCase):
    fixture: Any

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def test_composed_stages_match_independent_literal_trace(self):
        trace = run_synthetic_operator_slice(self.fixture["inputs"])
        self.assertEqual(trace["stage_order"], self.fixture["stage_order"])
        observed = flatten_trace(trace)
        self.assertEqual(set(observed), set(self.fixture["expected"]))
        for name, expected in self.fixture["expected"].items():
            self.assertAlmostEqual(observed[name], expected, delta=1e-12, msg=name)

    def test_router_selects_before_only_selected_situ_stages(self):
        trace = run_synthetic_operator_slice(self.fixture["inputs"])
        self.assertEqual(
            set(trace["selected_situ"]),
            {str(index) for index in trace["router"]["selected_experts"]},
        )

    def test_repeat_state_and_stage_order_mutation_reject(self):
        trace = run_synthetic_operator_slice(self.fixture["inputs"])
        again = run_synthetic_operator_slice(self.fixture["inputs"])
        self.assertEqual(trace, again)
        mutated_order = list(self.fixture["stage_order"])
        mutated_order[2], mutated_order[3] = mutated_order[3], mutated_order[2]
        with self.assertRaises(AssertionError):
            self.assertEqual(trace["stage_order"], mutated_order)
        changed_inputs = copy.deepcopy(self.fixture["inputs"])
        changed_inputs["conv_history"][0] += 0.5
        changed = run_synthetic_operator_slice(changed_inputs)
        self.assertNotEqual(trace["aggregate"], changed["aggregate"])

    def test_independent_compiled_c_trace_matches_full_fixture(self):
        compiler = shutil.which("cc") or self.fail(
            "C compiler required for independent composition oracle"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "inkling-operator-slice-oracle"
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
        for name, expected in self.fixture["expected"].items():
            self.assertAlmostEqual(observed[name], expected, delta=1e-12, msg=name)


if __name__ == "__main__":
    unittest.main()
