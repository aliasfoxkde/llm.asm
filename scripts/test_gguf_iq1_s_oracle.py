#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the standalone IQ1_S decoder."""

from __future__ import annotations

import ctypes
import hashlib
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from gguf_iq1_s import BLOCK_BYTES, IQ1S_GRID, decode_iq1_s

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq1_s_upstream_oracle.c"
GRID_SHA256 = "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a"


class IQ1SDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    tmp: Any

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="iq1-s-oracle-")
        so = Path(cls.tmp.name) / "oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(so)], check=True
        )
        cls.oracle = ctypes.CDLL(str(so)).ggml_iq1_s_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare(self, raw, n):
        py = decode_iq1_s(raw, (n, 256)).reshape(-1)
        src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        dst = (ctypes.c_float * (n * 256))()
        self.assertEqual(self.oracle(src, n, dst), 0)
        cv = np.ctypeslib.as_array(dst)
        np.testing.assert_array_equal(py.view(np.uint32), cv.view(np.uint32))
        return py

    def test_pinned_grid_hash(self):
        self.assertEqual(len(IQ1S_GRID), 2048)
        self.assertEqual(hashlib.sha256(struct.pack("<2048Q", *IQ1S_GRID)).hexdigest(), GRID_SHA256)

    def test_high_index_scale_and_negative_delta(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[2] = 255
        raw[34:36] = struct.pack("<H", 0x9005)
        out = self.compare(bytes(raw), 1)
        idx = 255 | (5 << 8)
        grid = np.frombuffer(struct.pack("<Q", IQ1S_GRID[idx]), dtype=np.int8)
        expected = 3 * (grid.astype(np.float32) - np.float32(0.125))
        np.testing.assert_array_equal(out[:8], expected)
        self.assertEqual(out.shape, (256,))

    def test_seeded_multiblock_with_fp16_edges(self):
        rng = np.random.default_rng(20261204)
        raw = bytearray(rng.integers(0, 256, 7 * BLOCK_BYTES, dtype=np.uint8).tobytes())
        for i, h in enumerate(("003c", "00b8", "0034", "00bc", "0000", "0001", "7bff")):
            raw[i * BLOCK_BYTES : i * BLOCK_BYTES + 2] = bytes.fromhex(h)
        self.compare(bytes(raw), 7)

    def test_zero_block_and_delta_signs(self):
        raw = bytearray(2 * BLOCK_BYTES)
        raw[BLOCK_BYTES : BLOCK_BYTES + 2] = bytes.fromhex("003c")
        raw[BLOCK_BYTES + 34 : BLOCK_BYTES + 36] = bytes.fromhex("0080")
        out = self.compare(bytes(raw), 2)
        np.testing.assert_array_equal(out[:256], np.zeros(256, dtype=np.float32))
        self.assertTrue(np.any(out[256:] < 0))

    def test_invalid_shape_and_payload_lengths(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_iq1_s(bytes(BLOCK_BYTES), (0, 256))
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_iq1_s(bytes(BLOCK_BYTES), (255,))
        with self.assertRaisesRegex(ValueError, "exactly 50 bytes"):
            decode_iq1_s(bytes(BLOCK_BYTES + 1), (256,))
        with self.assertRaisesRegex(ValueError, "exactly 100 bytes"):
            decode_iq1_s(bytes(BLOCK_BYTES), (512,))


if __name__ == "__main__":
    unittest.main()
