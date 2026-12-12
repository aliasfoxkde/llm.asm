#!/usr/bin/env python3
"""Deterministic tests for the standalone Q8_0 row-layout conversion."""

from __future__ import annotations

import unittest

import numpy as np

from repack_gguf_q8_0 import repack_q8_0_split_rows


class Q8RepackTest(unittest.TestCase):
    def test_two_blocks_move_scales_after_row_codes_without_value_change(self) -> None:
        codes_a = bytes(range(32))
        codes_b = bytes(range(128, 160))
        scale_a, scale_b = bytes.fromhex("003c"), bytes.fromhex("0038")
        source = scale_a + codes_a + scale_b + codes_b
        result = repack_q8_0_split_rows(source, 1, 64)
        self.assertEqual(result, codes_a + codes_b + scale_a + scale_b)

        source_values = np.concatenate(
            [
                np.frombuffer(codes_a, dtype=np.int8).astype(np.float32) * 1.0,
                np.frombuffer(codes_b, dtype=np.int8).astype(np.float32) * 0.5,
            ]
        )
        packed_codes = np.frombuffer(result[:64], dtype=np.int8).astype(np.float32)
        packed_scales = np.frombuffer(result[64:], dtype="<f2").astype(np.float32)
        split_values = np.concatenate(
            [packed_codes[:32] * packed_scales[0], packed_codes[32:] * packed_scales[1]]
        )
        np.testing.assert_array_equal(source_values, split_values)

    def test_multiple_rows_keep_per_row_code_scale_boundaries(self) -> None:
        row_a = bytes.fromhex("0040") + bytes([0xFF] * 32)
        row_b = bytes.fromhex("0038") + bytes([0x02] * 32)
        self.assertEqual(
            repack_q8_0_split_rows(row_a + row_b, 2, 32),
            bytes([0xFF] * 32) + bytes.fromhex("0040") + bytes([0x02] * 32) + bytes.fromhex("0038"),
        )

    def test_invalid_dimensions_and_payload_lengths_reject(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            repack_q8_0_split_rows(b"", 0, 32)
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            repack_q8_0_split_rows(bytes(34), 1, 31)
        with self.assertRaisesRegex(ValueError, "payload length"):
            repack_q8_0_split_rows(bytes(33), 1, 32)


if __name__ == "__main__":
    unittest.main()
