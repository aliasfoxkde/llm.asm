#!/usr/bin/env python3
"""Tests IQ2_XXS tensor decoding through the generic GGUF reader."""

from __future__ import annotations

import io
import unittest

import numpy as np
from gguf_iq2_xxs import BLOCK_BYTES, decode_iq2_xxs
from gguf_q2_to_asmbin import GGML_IQ2_XXS, GGUF


def read_values(raw, shape, declared=None):
    r = GGUF.__new__(GGUF)
    r.f = io.BytesIO(raw)
    n = "fixture.weight"
    r.tensors = {
        n: {
            "shape": shape,
            "type": GGML_IQ2_XXS,
            "start": 0,
            "nbytes": len(raw) if declared is None else declared,
        }
    }
    return r.read_f32(n)


class IQ2XXSReaderTests(unittest.TestCase):
    def test_reader_dispatches_and_decodes(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[6:10] = bytes((1, 0, 0, 0x70))
        out = read_values(bytes(raw), (256,))
        expected = decode_iq2_xxs(bytes(raw), (256,))
        np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
        self.assertEqual(out[0], -15.0)

    def test_reader_allows_alignment_gap(self):
        raw = bytes(BLOCK_BYTES) + bytes(32)
        out = read_values(raw, (256,), BLOCK_BYTES + 32)
        np.testing.assert_array_equal(out, np.zeros(256, dtype=np.float32))

    def test_reader_rejects_bad_shape_length_and_short_read(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            read_values(raw, (255,))
        with self.assertRaisesRegex(ValueError, "invalid IQ2_XXS byte length"):
            read_values(raw, (256,), BLOCK_BYTES - 1)
        with self.assertRaisesRegex(ValueError, "truncated IQ2_XXS payload"):
            read_values(raw[:-1], (256,), BLOCK_BYTES)


if __name__ == "__main__":
    unittest.main()
