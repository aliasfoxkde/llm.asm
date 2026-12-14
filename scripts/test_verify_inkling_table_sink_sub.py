#!/usr/bin/env python3
"""Tests for broadcast table-minus-sink subtraction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_inkling_table_sink_sub import broadcast_subtract  # noqa: E402


class TableSinkSubTests(unittest.TestCase):
    def test_sink_broadcasts_over_every_relative_position(self) -> None:
        table = np.full(1025 * 24 * 8, 5.0, dtype=np.float32)
        sink = np.arange(24 * 8, dtype=np.float32)
        output = broadcast_subtract(table, sink)
        shaped = output[0]
        self.assertEqual(shaped.shape, (24, 1025))
        for token in (0, 7):
            for head in (0, 23):
                expected = np.float32(5.0 - sink[token * 24 + head])
                np.testing.assert_array_equal(
                    output[token, head], np.full(1025, expected, dtype=np.float32)
                )

    def test_rejects_wrong_tensor_sizes(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected lengths"):
            broadcast_subtract(np.zeros(4, dtype=np.float32), np.zeros(2, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
