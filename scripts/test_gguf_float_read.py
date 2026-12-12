#!/usr/bin/env python3
"""Byte-level tests for GGUF F32/F16/BF16 widening used by the Qwen3 converter."""

from __future__ import annotations

import io
import unittest

from gguf_q2_to_asmbin import GGML_BF16, GGML_F16, GGML_F32, GGML_Q8_0, GGUF


def read_values(
    raw: bytes, ggml_type: int, shape: tuple[int, ...], declared_nbytes: int | None = None
):
    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(raw)
    name = "fixture.weight"
    reader.tensors = {
        name: {
            "shape": shape,
            "type": ggml_type,
            "start": 0,
            "nbytes": len(raw) if declared_nbytes is None else declared_nbytes,
        }
    }
    return reader.read_f32(name)


class GGUFFloatReadTest(unittest.TestCase):
    def test_f32_is_exact_little_endian_identity(self) -> None:
        raw = bytes.fromhex("00000000 00000080 0000c03f 000020c0")
        values = read_values(raw, GGML_F32, (4,))
        self.assertEqual(values.dtype.str, "<f4")
        self.assertEqual(
            values.view("<u4").tolist(), [0x00000000, 0x80000000, 0x3FC00000, 0xC0200000]
        )

    def test_bf16_widens_by_exact_high_word_placement(self) -> None:
        raw = bytes.fromhex("803f 20c0 0100 0000")
        values = read_values(raw, GGML_BF16, (4,))
        self.assertEqual(
            values.view("<u4").tolist(), [0x3F800000, 0xC0200000, 0x00010000, 0x00000000]
        )

    def test_f16_conversion_known_values(self) -> None:
        raw = bytes.fromhex("003c 00c1 0000 0080")
        values = read_values(raw, GGML_F16, (4,))
        self.assertEqual(values.tolist(), [1.0, -2.5, 0.0, -0.0])
        self.assertEqual(
            values.view("<u4").tolist(), [0x3F800000, 0xC0200000, 0x00000000, 0x80000000]
        )

    def test_q8_0_block_scale_and_signed_values(self) -> None:
        codes = list(range(-16, 16))
        raw = bytes.fromhex("003c") + bytes((value & 0xFF for value in codes))
        values = read_values(raw, GGML_Q8_0, (32,))
        self.assertEqual(values.tolist(), [float(value) for value in codes])

    def test_q8_0_multiple_blocks_preserve_row_order(self) -> None:
        first = bytes.fromhex("0038") + bytes((1 for _ in range(32)))  # scale 0.5
        second = bytes.fromhex("0040") + bytes((0xFF for _ in range(32)))  # scale 2, code -1
        values = read_values(first + second, GGML_Q8_0, (2, 32))
        self.assertEqual(values[0].tolist(), [0.5] * 32)
        self.assertEqual(values[1].tolist(), [-2.0] * 32)

    def test_q8_0_rejects_invalid_shape_and_lengths(self) -> None:
        raw = bytes.fromhex("003c") + bytes(32)
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            read_values(raw, GGML_Q8_0, (31,))
        with self.assertRaisesRegex(ValueError, "invalid Q8_0 byte length"):
            read_values(raw, GGML_Q8_0, (32,), declared_nbytes=33)
        with self.assertRaisesRegex(ValueError, "invalid Q8_0 byte length"):
            read_values(raw, GGML_Q8_0, (32,), declared_nbytes=98)
        with self.assertRaisesRegex(ValueError, "truncated Q8_0 payload"):
            read_values(raw[:-1], GGML_Q8_0, (32,), declared_nbytes=34)


if __name__ == "__main__":
    unittest.main()
