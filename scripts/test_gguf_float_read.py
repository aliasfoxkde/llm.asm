#!/usr/bin/env python3
"""Byte-level tests for GGUF F32/F16/BF16 widening used by the Qwen3 converter."""

from __future__ import annotations

import io
import unittest

from gguf_q2_to_asmbin import GGML_BF16, GGML_F16, GGML_F32, GGUF


def read_values(raw: bytes, ggml_type: int, shape: tuple[int, ...]):
    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(raw)
    name = "fixture.weight"
    reader.tensors = {name: {"shape": shape, "type": ggml_type, "start": 0, "nbytes": len(raw)}}
    return reader.read_f32(name)


class GGUFFloatReadTest(unittest.TestCase):
    def test_f32_is_exact_little_endian_identity(self) -> None:
        raw = bytes.fromhex("00000000 00000080 0000c03f 000020c0")
        values = read_values(raw, GGML_F32, (4,))
        self.assertEqual(values.dtype.str, "<f4")
        self.assertEqual(values.view("<u4").tolist(), [0x00000000, 0x80000000, 0x3FC00000, 0xC0200000])

    def test_bf16_widens_by_exact_high_word_placement(self) -> None:
        raw = bytes.fromhex("803f 20c0 0100 0000")
        values = read_values(raw, GGML_BF16, (4,))
        self.assertEqual(values.view("<u4").tolist(), [0x3F800000, 0xC0200000, 0x00010000, 0x00000000])

    def test_f16_conversion_known_values(self) -> None:
        raw = bytes.fromhex("003c 00c1 0000 0080")
        values = read_values(raw, GGML_F16, (4,))
        self.assertEqual(values.tolist(), [1.0, -2.5, 0.0, -0.0])
        self.assertEqual(values.view("<u4").tolist(), [0x3F800000, 0xC0200000, 0x00000000, 0x80000000])


if __name__ == "__main__":
    unittest.main()
