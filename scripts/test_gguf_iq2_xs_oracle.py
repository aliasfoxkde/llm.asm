#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the standalone IQ2_XS decoder."""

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
from gguf_iq2_xs import BLOCK_BYTES, IQ2XS_GRID, KSIGNS_IQ2XS, decode_iq2_xs

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq2_xs_upstream_oracle.c"
GRID_SHA256 = "06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de"
SIGNS_SHA256 = "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31"


class IQ2XSDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    tmp: Any

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="iq2-xs-oracle-")
        so = Path(cls.tmp.name) / "oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(so)], check=True
        )
        cls.oracle = ctypes.CDLL(str(so)).ggml_iq2_xs_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare(self, raw, n):
        py = decode_iq2_xs(raw, (n, 256)).reshape(-1)
        src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        dst = (ctypes.c_float * (n * 256))()
        self.assertEqual(self.oracle(src, n, dst), 0)
        c = np.ctypeslib.as_array(dst)
        np.testing.assert_array_equal(py.view(np.uint32), c.view(np.uint32))
        return py

    def test_pinned_codebook_and_sign_tables(self):
        self.assertEqual(len(IQ2XS_GRID), 512)
        self.assertEqual(len(KSIGNS_IQ2XS), 128)
        self.assertEqual(hashlib.sha256(struct.pack("<512Q", *IQ2XS_GRID)).hexdigest(), GRID_SHA256)
        self.assertEqual(hashlib.sha256(bytes(KSIGNS_IQ2XS)).hexdigest(), SIGNS_SHA256)

    def test_directed_grid_sign_and_both_scale_nibbles(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[2:4] = struct.pack("<H", (1 << 9) | 511)
        raw[4:6] = struct.pack("<H", 0)
        raw[6:8] = struct.pack("<H", 0)
        raw[66] = 0x21
        out = self.compare(bytes(raw), 1)
        self.assertLess(out[0], 0)
        self.assertEqual(out[8], 3.0)
        self.assertNotEqual(out[0], out[16])

    def test_seeded_multiblock_with_special_fp16_scales(self):
        rng = np.random.default_rng(20261204)
        raw = bytearray(rng.integers(0, 256, 8 * BLOCK_BYTES, dtype=np.uint8).tobytes())
        for i, h in enumerate(("003c", "00b8", "0034", "00bc", "0000", "0001", "7bff", "fc00")):
            raw[i * BLOCK_BYTES : i * BLOCK_BYTES + 2] = bytes.fromhex(h)
        self.compare(bytes(raw), 8)

    def test_zero_block_and_negative_scale(self):
        raw = bytearray(2 * BLOCK_BYTES)
        raw[BLOCK_BYTES : BLOCK_BYTES + 2] = bytes.fromhex("00b8")
        raw[BLOCK_BYTES + 2 : BLOCK_BYTES + 66] = bytes(range(64))
        raw[-8:] = bytes((0x21,) * 8)
        out = self.compare(bytes(raw), 2)
        np.testing.assert_array_equal(out[:256], np.zeros(256, dtype=np.float32))
        self.assertTrue(np.any(out[256:] < 0))

    def test_invalid_shape_and_payload_lengths(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_iq2_xs(bytes(BLOCK_BYTES), (0, 256))
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_iq2_xs(bytes(BLOCK_BYTES), (255,))
        with self.assertRaisesRegex(ValueError, "exactly 74 bytes"):
            decode_iq2_xs(bytes(BLOCK_BYTES + 1), (256,))
        with self.assertRaisesRegex(ValueError, "exactly 148 bytes"):
            decode_iq2_xs(bytes(BLOCK_BYTES), (512,))


if __name__ == "__main__":
    unittest.main()
