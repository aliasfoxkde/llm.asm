import unittest

import numpy as np
from verify_inkling_ffn_router_weight_norm_capture import (
    EPSILON,
    TOP_K,
    validate_normalization,
)


class InklingFfnRouterWeightNormCaptureTests(unittest.TestCase):
    def test_validate_normalization_accepts_correct_values(self):
        weights = np.ones((8, TOP_K), dtype=np.float32)
        sums = np.sum(weights.astype(np.float64), axis=1, dtype=np.float64).astype(np.float32)
        denominators = (sums.astype(np.float64) + EPSILON).astype(np.float32)
        normalized = (weights.astype(np.float64) / denominators.astype(np.float64)[:, None]).astype(
            np.float32
        )
        result = validate_normalization(weights, sums, denominators, normalized)
        self.assertEqual(result["selected_weight_values"], 8 * TOP_K)
        self.assertEqual(result["sum_values"], 8)
        self.assertLess(result["max_abs_sum_error_vs_f64"], 2e-6)

    def test_validate_normalization_rejects_nonfinite(self):
        weights = np.ones((8, TOP_K), dtype=np.float32)
        sums = np.ones(8, dtype=np.float32)
        denominators = np.ones(8, dtype=np.float32)
        normalized = np.ones((8, TOP_K), dtype=np.float32)
        weights[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_normalization(weights, sums, denominators, normalized)

    def test_validate_normalization_rejects_wrong_epsilon(self):
        weights = np.ones((8, TOP_K), dtype=np.float32)
        sums = np.ones(8, dtype=np.float32)
        denominators = np.ones(8, dtype=np.float32)
        normalized = np.ones((8, TOP_K), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "model epsilon differs"):
            validate_normalization(weights, sums, denominators, normalized, epsilon=1e-10)

    def test_validate_normalization_rejects_wrong_sums(self):
        weights = np.ones((8, TOP_K), dtype=np.float32)
        sums = np.zeros(8, dtype=np.float32)  # Wrong: should be 8.0
        denominators = np.ones(8, dtype=np.float32)
        normalized = np.ones((8, TOP_K), dtype=np.float32)
        with self.assertRaisesRegex(AssertionError, "router row sums differ"):
            validate_normalization(weights, sums, denominators, normalized)

    def test_validate_normalization_rejects_wrong_denominator(self):
        weights = np.ones((8, TOP_K), dtype=np.float32)
        sums = np.full(8, 8.0, dtype=np.float32)
        denominators = np.zeros(8, dtype=np.float32)  # Wrong: should be 8.0 + epsilon
        normalized = np.ones((8, TOP_K), dtype=np.float32)
        with self.assertRaisesRegex(AssertionError, "epsilon-adjusted denominator differs"):
            validate_normalization(weights, sums, denominators, normalized)

    def test_validate_normalization_rejects_wrong_normalized(self):
        weights = np.ones((8, TOP_K), dtype=np.float32)
        sums = np.full(8, 8.0, dtype=np.float32)
        denominators = (sums.astype(np.float64) + EPSILON).astype(np.float32)
        normalized = np.zeros((8, TOP_K), dtype=np.float32)  # Wrong: should be 1/8
        with self.assertRaisesRegex(AssertionError, "normalized router weights differ"):
            validate_normalization(weights, sums, denominators, normalized)


if __name__ == "__main__":
    unittest.main()
