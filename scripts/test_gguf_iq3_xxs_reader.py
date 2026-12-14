#!/usr/bin/env python3
"""Tests IQ3_XXS tensor decoding through the generic GGUF reader."""

from __future__ import annotations

import io
import unittest

import numpy as np
from gguf_iq3_xxs import BLOCK_BYTES, decode_iq3_xxs
from gguf_q2_to_asmbin import GGML_IQ3_XXS, GGUF


def read_values(raw, shape, declared_nbytes=None):
    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(raw)
    name = "fixture.weight"
    reader.tensors = {
        name: {
            "shape": shape,
            "type": GGML_IQ3_XXS,
            "start": 0,
            "nbytes": len(raw) if declared_nbytes is None else declared_nbytes,
        }
    }
    return reader.read_f32(name)


class IQ3XXSReaderTests(unittest.TestCase):
    def test_reader_decodes_source_backed_fixture(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[2] = 0
        raw[66:70] = bytes((0x81, 0x01, 0xFF, 0x70))
        values = read_values(bytes(raw), (256,))
        expected = decode_iq3_xxs(bytes(raw), (256,))
        np.testing.assert_array_equal(values.view(np.uint32), expected.view(np.uint32))
        self.assertEqual(values.shape, (256,))
        self.assertEqual(values[0], -15.0)

    def test_reader_allows_alignment_gap(self):
        raw = bytes(BLOCK_BYTES) + bytes(32)
        values = read_values(raw, (256,), BLOCK_BYTES + 32)
        np.testing.assert_array_equal(values, np.zeros(256, dtype=np.float32))

    def test_reader_rejects_bad_shape_length_and_short_read(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            read_values(raw, (255,))
        with self.assertRaisesRegex(ValueError, "invalid IQ3_XXS byte length"):
            read_values(raw, (256,), BLOCK_BYTES - 1)
        with self.assertRaisesRegex(ValueError, "truncated IQ3_XXS payload"):
            read_values(raw[:-1], (256,), BLOCK_BYTES)


if __name__ == "__main__":
    unittest.main()
