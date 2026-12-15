#!/usr/bin/env python3
"""Deterministic one-head attention tests for Inkling relative bias and sink math."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_attention_reference import one_head_attention_trace

FIXTURE = Path(__file__).parent / "reference/inkling_attention_scalar_oracles.json"
C_ORACLE = Path(__file__).parent / "reference/inkling_attention_scalar_oracle.c"


def assert_trace_matches(test: unittest.TestCase, actual: dict, expected: dict) -> None:
    test.assertEqual(set(actual), set(expected))
    for name, expected_value in expected.items():
        actual_value = actual[name]
        if isinstance(expected_value, list):
            test.assertEqual(len(actual_value), len(expected_value), name)
            for actual_item, expected_item in zip(actual_value, expected_value, strict=False):
                test.assertAlmostEqual(actual_item, expected_item, delta=1e-12, msg=name)
        else:
            test.assertAlmostEqual(actual_value, expected_value, delta=1e-12, msg=name)


class InklingAttentionReferenceTest(unittest.TestCase):
    fixture: Any

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def _trace(self) -> dict:
        return one_head_attention_trace(**self.fixture["inputs"])  # type: ignore[no-any-return]

    def test_relative_bias_scores_and_sink_softmax_match_literal_fixture(self):
        assert_trace_matches(self, self._trace(), self.fixture["expected"])

    def test_key_weights_plus_sink_weight_sum_to_one(self):
        trace = self._trace()
        self.assertAlmostEqual(sum(trace["key_weights"]) + trace["sink_weight"], 1.0, delta=1e-12)

    def test_fixture_mutations_are_rejected(self):
        expected = copy.deepcopy(self.fixture["expected"])
        expected["sink_weight"] += 0.01
        with self.assertRaises(AssertionError):
            assert_trace_matches(self, self._trace(), expected)

    def test_bad_key_or_relative_bias_shapes_fail_closed(self):
        inputs = dict(self.fixture["inputs"])
        inputs["keys"] = [[1.0], [1.0], [1.0]]
        with self.assertRaisesRegex(ValueError, "dimensions"):
            one_head_attention_trace(**inputs)
        inputs = dict(self.fixture["inputs"])
        inputs["relative_bias_by_key"] = [[1.0], [1.0], [1.0]]
        with self.assertRaisesRegex(ValueError, "relative-bias dimensions"):
            one_head_attention_trace(**inputs)

    def test_fixture_matches_independent_compiled_c_transcription(self):
        compiler = shutil.which("cc") or self.fail(
            "C compiler required for independent scalar oracle"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "inkling-attention-oracle"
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
