#!/usr/bin/env python3
"""Tests Q6_K decoding through the generic GGUF reader."""

from __future__ import annotations

import io
import unittest

import numpy as np

from gguf_q2_to_asmbin import GGML_Q6_K, GGUF
from gguf_q6_k import BLOCK_BYTES


def read_values(raw: bytes, shape: tuple[int, ...], declared_nbytes: int | None = None):
    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(raw)
    name = "fixture.weight"
    reader.tensors = {
        name: {
            "shape": shape,
            "type": GGML_Q6_K,
            "start": 0,
            "nbytes": len(raw) if declared_nbytes is None else declared_nbytes,
        }
    }
    return reader.read_f32(name)


class Q6KReaderTests(unittest.TestCase):
    def test_reader_decodes_zero_block(self):
        values = read_values(bytes(BLOCK_BYTES), (256,))
        np.testing.assert_array_equal(values, np.zeros(256, dtype=np.float32))

    def test_reader_allows_gguf_alignment_gap(self):
        raw = bytes(BLOCK_BYTES) + bytes(32)
        values = read_values(raw, (256,), declared_nbytes=BLOCK_BYTES + 32)
        np.testing.assert_array_equal(values, np.zeros(256, dtype=np.float32))

    def test_reader_rejects_invalid_shape_and_lengths(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            read_values(raw, (255,))
        with self.assertRaisesRegex(ValueError, "invalid Q6_K byte length"):
            read_values(raw, (256,), declared_nbytes=BLOCK_BYTES - 1)
        with self.assertRaisesRegex(ValueError, "truncated Q6_K payload"):
            read_values(raw[:-1], (256,), declared_nbytes=BLOCK_BYTES)


if __name__ == "__main__":
    unittest.main()
