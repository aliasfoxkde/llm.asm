#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the isolated Q5_K decoder."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from gguf_q5_k import BLOCK_BYTES, decode_q5_k

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/q5_k_upstream_oracle.c"


class Q5KDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="q5-k-oracle-")
        library = Path(cls.tempdir.name) / "libq5_k_oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(SOURCE), "-o", str(library)],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(library)).ggml_q5_k_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_high_bit_plane_masks_and_nibble_order(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:4] = bytes.fromhex("003c 0000")
        raw[4:8] = bytes((1, 1, 1, 1))
        raw[8:12] = bytes((0, 0, 0, 0))
        for j in range(4, 8):
            raw[4 + j + 4] = 1
        raw[16:48] = bytes([0xFF] * 32)
        raw[48:] = bytes([0x21] * 128)
        values = decode_q5_k(bytes(raw), (256,))
        expected = np.concatenate(
            [np.asarray(([17.0] * 32) + ([18.0] * 32), dtype=np.float32) for _ in range(4)]
        )
        np.testing.assert_array_equal(values, expected)

    def test_multiblock_decoder_matches_compiled_oracle_bitwise(self):
        rng = np.random.default_rng(20261204)
        blocks = []
        for d, dm in (("003c", "0038"), ("4000", "0000"), ("b800", "3400")):
            blocks.append(
                bytes.fromhex(d + " " + dm) + rng.integers(0, 256, 172, dtype=np.uint8).tobytes()
            )
        raw = b"".join(blocks)
        python_values = decode_q5_k(raw, (3, 256)).reshape(-1)
        input_array = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        output = (ctypes.c_float * 768)()
        self.assertEqual(self.oracle(input_array, 3, output), 0)
        np.testing.assert_array_equal(
            python_values.view(np.uint32), np.ctypeslib.as_array(output).view(np.uint32)
        )

    def test_invalid_shapes_and_payload_lengths(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_q5_k(raw, (255,))
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_q5_k(raw, (0, 256))
        with self.assertRaisesRegex(ValueError, "exactly 176 bytes"):
            decode_q5_k(raw + b"\\x00", (256,))
        with self.assertRaisesRegex(ValueError, "exactly 352 bytes"):
            decode_q5_k(raw, (512,))


if __name__ == "__main__":
    unittest.main()
