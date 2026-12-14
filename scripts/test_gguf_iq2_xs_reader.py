#!/usr/bin/env python3
"""Tests IQ2_XS tensor decoding through the generic GGUF reader."""

from __future__ import annotations

import io
import struct
import unittest

import numpy as np
from gguf_iq2_xs import BLOCK_BYTES, decode_iq2_xs
from gguf_q2_to_asmbin import GGML_IQ2_XS, GGUF


def read_values(raw, shape, declared=None):
    r = GGUF.__new__(GGUF)
    r.f = io.BytesIO(raw)
    name = "fixture.weight"
    r.tensors = {
        name: {
            "shape": shape,
            "type": GGML_IQ2_XS,
            "start": 0,
            "nbytes": len(raw) if declared is None else declared,
        }
    }
    return r.read_f32(name)


class IQ2XSReaderTests(unittest.TestCase):
    def test_reader_dispatches_and_decodes(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[2:4] = struct.pack("<H", (1 << 9) | 511)
        raw[4:6] = struct.pack("<H", 0)
        raw[66] = 0x21
        out = read_values(bytes(raw), (256,))
        expected = decode_iq2_xs(bytes(raw), (256,))
        np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
        self.assertLess(out[0], 0)
        self.assertEqual(out[8], 3.0)

    def test_reader_allows_alignment_gap(self):
        raw = bytes(BLOCK_BYTES) + bytes(32)
        out = read_values(raw, (256,), BLOCK_BYTES + 32)
        np.testing.assert_array_equal(out, np.zeros(256, dtype=np.float32))

    def test_reader_rejects_bad_shape_length_and_short_read(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            read_values(raw, (255,))
        with self.assertRaisesRegex(ValueError, "invalid IQ2_XS byte length"):
            read_values(raw, (256,), BLOCK_BYTES - 1)
        with self.assertRaisesRegex(ValueError, "truncated IQ2_XS payload"):
            read_values(raw[:-1], (256,), BLOCK_BYTES)


if __name__ == "__main__":
    unittest.main()
