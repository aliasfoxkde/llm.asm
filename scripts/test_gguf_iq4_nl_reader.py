#!/usr/bin/env python3
"""Tests IQ4_NL through the generic GGUF tensor reader."""

from __future__ import annotations

import io
import unittest

import numpy as np

from gguf_q2_to_asmbin import GGML_IQ4_NL, GGUF
from gguf_iq4_nl import KVALUES_IQ4NL


def read_values(raw: bytes, shape: tuple[int, ...], declared_nbytes: int | None = None):
    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(raw)
    name = "fixture.weight"
    reader.tensors = {
        name: {
            "shape": shape,
            "type": GGML_IQ4_NL,
            "start": 0,
            "nbytes": len(raw) if declared_nbytes is None else declared_nbytes,
        }
    }
    return reader.read_f32(name)


class IQ4NLReaderTests(unittest.TestCase):
    def test_reader_decodes_low_then_high_lookup_values(self):
        raw = bytes.fromhex("003c") + bytes((i | ((15 - i) << 4)) for i in range(16))
        values = read_values(raw, (32,))
        expected = np.concatenate((KVALUES_IQ4NL, KVALUES_IQ4NL[::-1])).astype(np.float32)
        np.testing.assert_array_equal(values, expected)

    def test_reader_allows_gguf_alignment_gap(self):
        raw = bytes.fromhex("0038") + bytes([0x88] * 16) + bytes(32)
        values = read_values(raw, (32,), declared_nbytes=50)
        self.assertEqual(values.tolist(), [0.5] * 32)

    def test_reader_rejects_shape_and_declared_length_errors(self):
        one_block = bytes(18)
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            read_values(one_block, (31,))
        with self.assertRaisesRegex(ValueError, "invalid IQ4_NL byte length"):
            read_values(one_block, (32,), declared_nbytes=17)
        with self.assertRaisesRegex(ValueError, "truncated IQ4_NL payload"):
            read_values(one_block[:-1], (32,), declared_nbytes=18)


if __name__ == "__main__":
    unittest.main()
