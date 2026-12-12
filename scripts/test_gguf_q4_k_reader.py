#!/usr/bin/env python3
"""Tests Q4_K decoding through the generic GGUF reader."""

from __future__ import annotations

import io
import unittest

import numpy as np

from gguf_q2_to_asmbin import GGML_Q4_K, GGUF


def read_values(raw: bytes, shape: tuple[int, ...], declared_nbytes: int | None = None):
    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(raw)
    name = "fixture.weight"
    reader.tensors = {
        name: {
            "shape": shape,
            "type": GGML_Q4_K,
            "start": 0,
            "nbytes": len(raw) if declared_nbytes is None else declared_nbytes,
        }
    }
    return reader.read_f32(name)


class Q4KReaderTests(unittest.TestCase):
    def test_reader_decodes_grouped_scale_minimum_and_quants(self):
        raw = bytearray(144)
        raw[:4] = bytes.fromhex("003c 0038")
        raw[4:12] = bytes((1, 2, 3, 4, 8, 9, 10, 11))
        raw[16:] = bytes([0x21] * 128)
        values = read_values(bytes(raw), (256,))
        self.assertEqual(values.shape, (256,))
        self.assertEqual(values[:32].tolist(), [-3.0] * 32)
        self.assertEqual(values[32:64].tolist(), [-0.5] * 32)

    def test_reader_allows_gguf_alignment_gap(self):
        raw = bytes(144) + bytes(32)
        values = read_values(raw, (256,), declared_nbytes=176)
        np.testing.assert_array_equal(values, np.zeros(256, dtype=np.float32))

    def test_reader_rejects_invalid_shape_and_payload_lengths(self):
        raw = bytes(144)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            read_values(raw, (255,))
        with self.assertRaisesRegex(ValueError, "invalid Q4_K byte length"):
            read_values(raw, (256,), declared_nbytes=143)
        with self.assertRaisesRegex(ValueError, "truncated Q4_K payload"):
            read_values(raw[:-1], (256,), declared_nbytes=144)


if __name__ == "__main__":
    unittest.main()
