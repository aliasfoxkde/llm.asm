#!/usr/bin/env python3
"""Focused tests for the F32 relative-table reference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_inkling_relative_sink_math import f32_table_projection  # noqa: E402


class RelativeSinkMathTests(unittest.TestCase):
    def test_table_matmul_reduces_each_relative_row_for_each_head(self) -> None:
        weight = np.zeros((1025, 16), dtype=np.float32)
        weight[0] = np.arange(1, 17, dtype=np.float32)
        activation = np.ones((24, 16), dtype=np.float32)
        output = f32_table_projection(weight, activation)
        self.assertEqual(output.shape, (24, 1025))
        np.testing.assert_array_equal(output[:, 0], np.full(24, 136.0, dtype=np.float32))
        self.assertTrue(np.array_equal(output[:, 1:], np.zeros((24, 1024), dtype=np.float32)))

    def test_table_matmul_rejects_wrong_weight_shape(self) -> None:
        weight = np.zeros((1024, 16), dtype=np.float32)
        activation = np.ones((24, 16), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            f32_table_projection(weight, activation)

    def test_table_matmul_rejects_wrong_activation_shape(self) -> None:
        weight = np.zeros((1025, 16), dtype=np.float32)
        activation = np.ones((23, 16), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            f32_table_projection(weight, activation)


if __name__ == "__main__":
    unittest.main()
