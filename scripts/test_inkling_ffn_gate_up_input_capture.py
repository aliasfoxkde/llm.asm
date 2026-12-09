#!/usr/bin/env python3
"""Tests for the exact IQ3_XXS gate/up input bridges."""

from __future__ import annotations

import unittest

import numpy as np
from verify_inkling_ffn_gate_up_input_capture import require_bitwise_match


class GateUpInputBridgeTest(unittest.TestCase):
    def test_accepts_exact_f32_and_id_bridges(self) -> None:
        expected = np.arange(64, dtype=np.float32)
        actual = expected.copy()
        require_bitwise_match("activation", expected, actual, "11")

    def test_rejects_value_or_shape_mutation(self) -> None:
        expected = np.arange(64, dtype=np.float32)
        altered = expected.copy()
        altered[0] += np.float32(0.01)
        with self.assertRaisesRegex(AssertionError, "differs at slot 29"):
            require_bitwise_match("activation", expected, altered, "29")
        with self.assertRaisesRegex(AssertionError, "differs at slot 41"):
            require_bitwise_match("ids", expected, expected.reshape(8, 8), "41")


if __name__ == "__main__":
    unittest.main()
