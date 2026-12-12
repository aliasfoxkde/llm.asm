#!/usr/bin/env python3
"""Tests Q5_K decoding through the generic GGUF reader."""

from __future__ import annotations

import io
import unittest

import numpy as np

from gguf_q2_to_asmbin import GGML_Q5_K, GGUF
from gguf_q5_k import BLOCK_BYTES


def read_values(raw: bytes, shape: tuple[int, ...], declared_nbytes: int | None = None):
    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(raw)
    name = "fixture.weight"
    reader.tensors = {
        name: {
            "shape": shape,
            "type": GGML_Q5_K,
            "start": 0,
            "nbytes": len(raw) if declared_nbytes is None else declared_nbytes,
        }
    }
    return reader.read_f32(name)


class Q5KReaderTests(unittest.TestCase):
    def test_reader_decodes_high_bit_plane(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:4] = bytes.fromhex("003c 0000")
        raw[4:8] = bytes([1] * 4)
        raw[8:12] = bytes([0] * 4)
        raw[12:16] = bytes([1] * 4)
        raw[16:48] = bytes([0xFF] * 32)
        raw[48:] = bytes([0x21] * 128)
        values = read_values(bytes(raw), (256,))
        expected = np.concatenate(
            [np.asarray(([17.0] * 32) + ([18.0] * 32), dtype=np.float32) for _ in range(4)]
        )
        np.testing.assert_array_equal(values, expected)

    def test_reader_allows_gguf_alignment_gap(self):
        raw = bytes(176) + bytes(32)
        values = read_values(raw, (256,), declared_nbytes=208)
        np.testing.assert_array_equal(values, np.zeros(256, dtype=np.float32))

    def test_reader_rejects_invalid_shape_and_lengths(self):
        raw = bytes(176)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            read_values(raw, (255,))
        with self.assertRaisesRegex(ValueError, "invalid Q5_K byte length"):
            read_values(raw, (256,), declared_nbytes=175)
        with self.assertRaisesRegex(ValueError, "truncated Q5_K payload"):
            read_values(raw[:-1], (256,), declared_nbytes=176)


if __name__ == "__main__":
    unittest.main()
