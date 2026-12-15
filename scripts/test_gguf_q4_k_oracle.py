#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the isolated Q4_K block decoder."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from gguf_q4_k import BLOCK_BYTES, decode_q4_k

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/q4_k_upstream_oracle.c"


class Q4KDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="q4-k-oracle-")
        library = Path(cls.tempdir.name) / "libq4_k_oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(SOURCE), "-o", str(library)],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(library)).ggml_q4_k_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_distinct_scale_min_groups_and_nibble_order(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:4] = bytes.fromhex("003c 0038")  # d=1, dmin=0.5
        # Main group factors 1..4; paired minimum factors 8..11.
        raw[4:12] = bytes((1, 2, 3, 4, 8, 9, 10, 11))
        # Packed high groups use six-bit scale/min values 5..8 and 12..15.
        for j in range(4, 8):
            scale = j + 1
            minimum = j + 8
            raw[4 + j + 4] = ((minimum & 0x0F) << 4) | (scale & 0x0F)
            raw[4 + j - 4] |= (scale >> 4) << 6
            raw[4 + j] |= (minimum >> 4) << 6
        raw[16:] = bytes([0x21] * 128)
        got = decode_q4_k(bytes(raw), (256,))
        expected = []
        for index in range(8):
            scale = index + 1
            minimum = index + 8
            quant = 1 if index % 2 == 0 else 2
            expected.extend([scale * quant - 0.5 * minimum] * 32)
        np.testing.assert_array_equal(got, np.asarray(expected, dtype=np.float32))

    def test_multiblock_python_matches_compiled_oracle_bitwise(self):
        rng = np.random.default_rng(20261204)
        blocks = []
        for scale, minimum in (("003c", "0038"), ("0040", "0000"), ("3800", "3400")):
            blocks.append(
                bytes.fromhex(scale + " " + minimum)
                + rng.integers(0, 256, 140, dtype=np.uint8).tobytes()
            )
        raw = b"".join(blocks)
        python_values = decode_q4_k(raw, (3, 256)).reshape(-1)
        input_array = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        output_array = (ctypes.c_float * 768)()
        self.assertEqual(self.oracle(input_array, 3, output_array), 0)
        np.testing.assert_array_equal(
            python_values.view(np.uint32), np.ctypeslib.as_array(output_array).view(np.uint32)
        )

    def test_shape_and_payload_lengths_rejected(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_q4_k(raw, (255,))
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_q4_k(raw, (0, 256))
        with self.assertRaisesRegex(ValueError, "exactly 144 bytes"):
            decode_q4_k(raw + b"\\x00", (256,))
        with self.assertRaisesRegex(ValueError, "exactly 288 bytes"):
            decode_q4_k(raw, (512,))


if __name__ == "__main__":
    unittest.main()
