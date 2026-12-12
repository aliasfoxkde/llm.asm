#!/usr/bin/env python3
"""Exact byte-parity checks for the batched Q4_0 matrix exporter."""

import unittest

import numpy as np

from export_weights import quantize_matrix_q4_0
from q4_0_ref import quantize_q4_0


class BatchedQ4ExportTests(unittest.TestCase):
    def test_matches_scalar_oracle_across_batches_shapes_and_ties(self):
        rng = np.random.default_rng(20261204)
        cases = [
            rng.normal(size=(1, 32)).astype(np.float32),
            rng.normal(size=(19, 96)).astype(np.float32),
            rng.normal(size=(65, 1024)).astype(np.float32),
        ]
        tied = np.ones((3, 64), dtype=np.float32)
        tied[:, 0] = -1.0
        cases.append(tied)
        cases.append(np.zeros((2, 128), dtype=np.float32))
        for matrix in cases:
            with self.subTest(shape=matrix.shape):
                expected = b"".join(quantize_q4_0(row) for row in matrix)
                self.assertEqual(quantize_matrix_q4_0(matrix), expected)

    def test_rejects_invalid_shapes_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            quantize_matrix_q4_0(np.zeros((2, 31), dtype=np.float32))
        values = np.zeros((2, 32), dtype=np.float32)
        values[1, 3] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            quantize_matrix_q4_0(values)


if __name__ == "__main__":
    unittest.main(verbosity=2)
