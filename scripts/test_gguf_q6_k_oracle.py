#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the isolated Q6_K decoder."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from gguf_q6_k import BLOCK_BYTES, decode_q6_k

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/q6_k_upstream_oracle.c"


class Q6KDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="q6-k-oracle-")
        library = Path(cls.tempdir.name) / "libq6_k_oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(SOURCE), "-o", str(library)],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(library)).ggml_q6_k_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_high_bit_plane_and_signed_group_scales(self):
        raw = bytearray(BLOCK_BYTES)
        raw[128:192] = bytes([0xE4] * 64)
        raw[192:208] = bytes([1] * 16)
        raw[208:210] = bytes.fromhex("003c")
        values = decode_q6_k(bytes(raw), (256,))
        expected = np.asarray(
            ([-32.0] * 32) + ([-16.0] * 32) + ([0.0] * 32) + ([16.0] * 32), dtype=np.float32
        )
        np.testing.assert_array_equal(values, np.tile(expected, 2))

    def test_multiblock_python_matches_compiled_oracle_bitwise(self):
        rng = np.random.default_rng(20261204)
        blocks = []
        for scale in ("003c", "4000", "b800"):
            blocks.append(
                rng.integers(0, 256, 208, dtype=np.uint8).tobytes() + bytes.fromhex(scale)
            )
        raw = b"".join(blocks)
        python_values = decode_q6_k(raw, (3, 256)).reshape(-1)
        input_array = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        output = (ctypes.c_float * 768)()
        self.assertEqual(self.oracle(input_array, 3, output), 0)
        np.testing.assert_array_equal(
            python_values.view(np.uint32), np.ctypeslib.as_array(output).view(np.uint32)
        )

    def test_invalid_shapes_and_payload_lengths(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_q6_k(raw, (255,))
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_q6_k(raw, (0, 256))
        with self.assertRaisesRegex(ValueError, "exactly 210 bytes"):
            decode_q6_k(raw + b"\\x00", (256,))
        with self.assertRaisesRegex(ValueError, "exactly 420 bytes"):
            decode_q6_k(raw, (512,))


if __name__ == "__main__":
    unittest.main()
