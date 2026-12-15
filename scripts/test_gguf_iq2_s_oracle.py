#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for standalone IQ2_S decoding."""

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
from gguf_iq2_s import BLOCK_BYTES, IQ2S_GRID, decode_iq2_s

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq2_s_upstream_oracle.c"
GRID_SHA256 = "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88"


class IQ2SDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    tmp: Any

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="iq2-s-oracle-")
        so = Path(cls.tmp.name) / "oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(so)], check=True
        )
        cls.oracle = ctypes.CDLL(str(so)).ggml_iq2_s_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare(self, raw, n):
        py = decode_iq2_s(raw, (n, 256)).reshape(-1)
        src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        dst = (ctypes.c_float * (n * 256))()
        self.assertEqual(self.oracle(src, n, dst), 0)
        cv = np.ctypeslib.as_array(dst)
        np.testing.assert_array_equal(py.view(np.uint32), cv.view(np.uint32))
        return py

    def test_pinned_grid_hash(self):
        self.assertEqual(len(IQ2S_GRID), 1024)
        self.assertEqual(hashlib.sha256(struct.pack("<1024Q", *IQ2S_GRID)).hexdigest(), GRID_SHA256)

    def test_extended_index_sign_and_scale_nibbles(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[2] = 255
        raw[66] = 3
        raw[34] = 1
        raw[74] = 0x21
        out = self.compare(bytes(raw), 1)
        self.assertLess(out[0], 0)
        self.assertNotEqual(out[0], out[16])
        self.assertTrue(np.any(out > 0))

    def test_seeded_multiblock_special_half_values(self):
        rng = np.random.default_rng(20261204)
        raw = bytearray(rng.integers(0, 256, 8 * BLOCK_BYTES, dtype=np.uint8).tobytes())
        for i, h in enumerate(("003c", "00b8", "0034", "00bc", "0000", "0001", "7bff", "fc00")):
            raw[i * BLOCK_BYTES : i * BLOCK_BYTES + 2] = bytes.fromhex(h)
        self.compare(bytes(raw), 8)

    def test_zero_block_and_negative_scale(self):
        raw = bytearray(2 * BLOCK_BYTES)
        raw[BLOCK_BYTES : BLOCK_BYTES + 2] = bytes.fromhex("00b8")
        raw[BLOCK_BYTES + 74 :] = bytes([0x21]) * 8
        out = self.compare(bytes(raw), 2)
        np.testing.assert_array_equal(out[:256], np.zeros(256, dtype=np.float32))
        self.assertTrue(np.any(out[256:] < 0))

    def test_invalid_shape_and_payload_lengths(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_iq2_s(bytes(BLOCK_BYTES), (0, 256))
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_iq2_s(bytes(BLOCK_BYTES), (255,))
        with self.assertRaisesRegex(ValueError, "exactly 82 bytes"):
            decode_iq2_s(bytes(BLOCK_BYTES + 1), (256,))
        with self.assertRaisesRegex(ValueError, "exactly 164 bytes"):
            decode_iq2_s(bytes(BLOCK_BYTES), (512,))


if __name__ == "__main__":
    unittest.main()
