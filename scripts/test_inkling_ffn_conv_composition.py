#!/usr/bin/env python3
"""Tests for exact residual scaling after the static FFN convolution."""

from __future__ import annotations

import unittest

import numpy as np
from verify_inkling_ffn_conv_composition import validate_ffn_output


class FfnConvCompositionTest(unittest.TestCase):
    def test_accepts_exact_residual_and_scale(self) -> None:
        current = np.array([1.25, -2.0, 0.125], dtype=np.float32)
        convolution = np.array([-0.25, 1.0, 0.375], dtype=np.float32)
        scale = np.float32(1.0 / np.sqrt(np.float32(5)))
        actual = np.multiply(
            np.add(current, convolution, dtype=np.float32), scale, dtype=np.float32
        )
        result = validate_ffn_output(current, convolution, actual, 3)
        self.assertEqual(result["ffn_output_values"], 3)
        self.assertTrue(result["residual_scale_bitwise_match"])

    def test_rejects_wrong_output(self) -> None:
        current = np.ones(3, dtype=np.float32)
        convolution = np.zeros(3, dtype=np.float32)
        with self.assertRaisesRegex(AssertionError, "residual/scale"):
            validate_ffn_output(current, convolution, np.zeros(3, dtype=np.float32), 3)

    def test_rejects_mismatched_and_nonfinite_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimensions"):
            validate_ffn_output(np.ones(2), np.ones(3), np.ones(2), 3)
        bad = np.array([np.inf], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_ffn_output(bad, np.zeros(1), np.zeros(1), 3)


if __name__ == "__main__":
    unittest.main()
