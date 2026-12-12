#!/usr/bin/env python3
"""Tests IQ3_S tensor decoding through the generic GGUF reader."""

from __future__ import annotations

import io
import struct
import unittest

import numpy as np

from gguf_iq3_s import BLOCK_BYTES, IQ3S_GRID
from gguf_q2_to_asmbin import GGML_IQ3_S, GGUF


def read_values(raw: bytes, shape: tuple[int, ...], declared_nbytes: int | None = None):
    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(raw)
    name = "fixture.weight"
    reader.tensors = {
        name: {
            "shape": shape,
            "type": GGML_IQ3_S,
            "start": 0,
            "nbytes": len(raw) if declared_nbytes is None else declared_nbytes,
        }
    }
    return reader.read_f32(name)


class IQ3SReaderTests(unittest.TestCase):
    def test_reader_dispatches_and_decodes_high_index_signs_and_scales(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[66] = 1
        raw[74] = 0b10100101
        raw[106] = 0x21
        values = read_values(bytes(raw), (256,))
        codeword = struct.unpack("<4B", struct.pack("<I", IQ3S_GRID[256]))
        expected = [
            float(v * 3 * (-1 if raw[74] & (1 << i) else 1)) for i, v in enumerate(codeword)
        ]
        self.assertEqual(values[:4].tolist(), expected)
        self.assertEqual(values.shape, (256,))
        self.assertTrue(np.any(values < 0))

    def test_reader_allows_gguf_alignment_gap(self):
        raw = bytes(BLOCK_BYTES) + bytes(32)
        values = read_values(raw, (256,), declared_nbytes=BLOCK_BYTES + 32)
        np.testing.assert_array_equal(values, np.zeros(256, dtype=np.float32))

    def test_reader_rejects_invalid_shape_and_payload_lengths(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            read_values(raw, (255,))
        with self.assertRaisesRegex(ValueError, "invalid IQ3_S byte length"):
            read_values(raw, (256,), declared_nbytes=BLOCK_BYTES - 1)
        with self.assertRaisesRegex(ValueError, "truncated IQ3_S payload"):
            read_values(raw[:-1], (256,), declared_nbytes=BLOCK_BYTES)


if __name__ == "__main__":
    unittest.main()
