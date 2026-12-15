#!/usr/bin/env python3
"""Tests for selected router-weight normalization verification."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
from verify_inkling_ffn_router_weight_norm_capture import (
    EPSILON,
    validate_normalization,
)


class RouterWeightNormCaptureTest(unittest.TestCase):
    denominators: Any
    normalized: Any
    sums: Any
    weights: Any

    def setUp(self) -> None:
        self.weights = np.arange(1, 65, dtype=np.float32).reshape(8, 8) / 128
        sums = np.sum(self.weights, axis=1, dtype=np.float32)
        self.denominators = (sums.astype(np.float64) + EPSILON).astype(np.float32)
        self.normalized = (
            self.weights.astype(np.float64) / self.denominators.astype(np.float64)[:, None]
        ).astype(np.float32)
        self.sums = sums

    def test_accepts_f64_sum_and_division_oracle(self) -> None:
        result = validate_normalization(self.weights, self.sums, self.denominators, self.normalized)
        self.assertEqual(result["selected_weight_values"], 64)
        self.assertEqual(result["sum_values"], 8)
        self.assertEqual(result["max_abs_normalized_error_vs_f64_division"], 0.0)

    def test_rejects_wrong_sum_denominator_or_normalized_output(self) -> None:
        bad_sum = self.sums.copy()
        bad_sum[0] += 0.1
        with self.assertRaisesRegex(AssertionError, "row sums"):
            validate_normalization(self.weights, bad_sum, self.denominators, self.normalized)
        bad_denominator = self.denominators.copy()
        bad_denominator[0] += 0.1
        with self.assertRaisesRegex(AssertionError, "denominator"):
            validate_normalization(self.weights, self.sums, bad_denominator, self.normalized)
        bad_normalized = self.normalized.copy()
        bad_normalized[0, 0] += 0.1
        with self.assertRaisesRegex(AssertionError, "normalized router weights"):
            validate_normalization(self.weights, self.sums, self.denominators, bad_normalized)

    def test_rejects_nonfinite_inputs_and_wrong_epsilon(self) -> None:
        bad_weights = self.weights.copy()
        bad_weights[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_normalization(bad_weights, self.sums, self.denominators, self.normalized)
        with self.assertRaisesRegex(ValueError, "epsilon"):
            validate_normalization(
                self.weights, self.sums, self.denominators, self.normalized, 1e-5
            )


if __name__ == "__main__":
    unittest.main()
