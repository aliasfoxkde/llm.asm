#!/usr/bin/env python3
"""Focused tests for BF16xF32 reference and relative clipping."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_inkling_rcur_projection import (  # noqa: E402
    bf16_f32_projection,
    clip_rows,
    round_f32_to_bf16,
)


class RcurProjectionTests(unittest.TestCase):
    def test_f32_to_bf16_rounds_ties_to_even(self) -> None:
        values = np.asarray([1.00390625, 1.01171875], dtype=np.float32)
        actual = round_f32_to_bf16(values)
        self.assertEqual(actual.view(np.uint32).tolist(), [0x3F800000, 0x3F820000])

    def test_bf16_matrix_projection_uses_bf16_activation(self) -> None:
        weights = np.asarray([[1.0, -2.0], [0.5, 3.0]], dtype=np.float32)
        words = (weights.view(np.uint32) >> 16).astype("<u2")
        activation = np.asarray([1.00390625, 2.0], dtype=np.float32)
        result = bf16_f32_projection(words.tobytes(), activation, rows=2, columns=2)
        rounded = round_f32_to_bf16(activation)
        expected = np.asarray(
            np.sum(
                weights.astype(np.float64) * rounded.astype(np.float64), axis=1, dtype=np.float64
            ),
            dtype=np.float32,
        )
        np.testing.assert_array_equal(result, expected)

    def test_clip_rows_limits_each_relative_head(self) -> None:
        values = np.zeros((24, 16), dtype=np.float32)
        values[:, :2] = 100.0
        clipped = clip_rows(values, np.ones_like(values), np.float32(8.0))
        norms = np.sqrt(np.sum(clipped.astype(np.float64) ** 2, axis=1))
        self.assertTrue(np.all(norms <= 8.00001))
        self.assertTrue(np.all(norms > 7.99))


if __name__ == "__main__":
    unittest.main()
