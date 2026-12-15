#!/usr/bin/env python3
"""Tests for exact selected-probability gathering at the Inkling MoE seam."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
from verify_inkling_ffn_router_weights_capture import validate_gather


class RouterWeightsCaptureTest(unittest.TestCase):
    expected: Any
    probabilities: Any
    selected: Any

    def setUp(self) -> None:
        self.probabilities = np.arange(8 * 128, dtype=np.float32).reshape(8, 128) / 1024
        self.selected = np.tile(np.arange(8, dtype=np.int32), (8, 1))
        self.expected = np.take_along_axis(self.probabilities, self.selected, axis=1)

    def test_exact_probability_gather(self) -> None:
        result = validate_gather(self.probabilities, self.selected, self.expected)
        self.assertEqual(result["gathered_values"], 64)
        self.assertTrue(result["bitwise_equal_to_indexed_probabilities"])

    def test_rejects_wrong_selected_weight(self) -> None:
        actual = self.expected.copy()
        actual[0, 0] += 0.01
        with self.assertRaisesRegex(AssertionError, "differ"):
            validate_gather(self.probabilities, self.selected, actual)

    def test_rejects_out_of_range_id_and_nonfinite_probability(self) -> None:
        selected = self.selected.copy()
        selected[0, 0] = 128
        with self.assertRaisesRegex(ValueError, "out of range"):
            validate_gather(self.probabilities, selected, self.expected)
        probabilities = self.probabilities.copy()
        probabilities[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_gather(probabilities, self.selected, self.expected)


if __name__ == "__main__":
    unittest.main()
