#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the standalone IQ2_XXS decoder."""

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
from gguf_iq2_xxs import BLOCK_BYTES, IQ2XXS_GRID, KSIGNS_IQ2XS, decode_iq2_xxs

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq2_xxs_upstream_oracle.c"
GRID_SHA256 = "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54"
SIGNS_SHA256 = "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31"


class IQ2XXSDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    tmp: Any

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="iq2-xxs-oracle-")
        so = Path(cls.tmp.name) / "oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(so)], check=True
        )
        cls.oracle = ctypes.CDLL(str(so)).ggml_iq2_xxs_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare(self, raw, n):
        py = decode_iq2_xxs(raw, (n, 256)).reshape(-1)
        src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        dst = (ctypes.c_float * (n * 256))()
        self.assertEqual(self.oracle(src, n, dst), 0)
        c = np.ctypeslib.as_array(dst)
        np.testing.assert_array_equal(py.view(np.uint32), c.view(np.uint32))
        return py

    def test_pinned_codebook_and_sign_tables(self):
        self.assertEqual(len(IQ2XXS_GRID), 256)
        self.assertEqual(len(KSIGNS_IQ2XS), 128)
        self.assertEqual(
            hashlib.sha256(struct.pack("<256Q", *IQ2XXS_GRID)).hexdigest(), GRID_SHA256
        )
        self.assertEqual(hashlib.sha256(bytes(KSIGNS_IQ2XS)).hexdigest(), SIGNS_SHA256)

    def test_grid_indices_signs_and_scale(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[6:10] = bytes((1, 0, 0, 0x70))
        out = self.compare(bytes(raw), 1)
        self.assertEqual(out[0], -15.0)
        self.assertTrue(np.any(out < 0))
        self.assertTrue(np.any(out > 0))

    def test_seeded_multiblock_bitwise_parity(self):
        rng = np.random.default_rng(20261204)
        raw = bytearray(rng.integers(0, 256, 9 * BLOCK_BYTES, dtype=np.uint8).tobytes())
        for i, h in enumerate(
            ("003c", "00b8", "0034", "00bc", "0000", "0001", "7bff", "fc00", "7c00")
        ):
            raw[i * BLOCK_BYTES : i * BLOCK_BYTES + 2] = bytes.fromhex(h)
        self.compare(bytes(raw), 9)

    def test_zero_block_and_negative_scale(self):
        raw = bytearray(2 * BLOCK_BYTES)
        raw[BLOCK_BYTES : BLOCK_BYTES + 2] = bytes.fromhex("00b8")
        raw[BLOCK_BYTES + 2 :] = bytes(range(64))
        out = self.compare(bytes(raw), 2)
        np.testing.assert_array_equal(out[:256], np.zeros(256, dtype=np.float32))
        self.assertTrue(np.any(out[256:] < 0))

    def test_invalid_shape_and_payload_lengths(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_iq2_xxs(bytes(BLOCK_BYTES), (0, 256))
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_iq2_xxs(bytes(BLOCK_BYTES), (255,))
        with self.assertRaisesRegex(ValueError, "exactly 66 bytes"):
            decode_iq2_xxs(bytes(BLOCK_BYTES + 1), (256,))
        with self.assertRaisesRegex(ValueError, "exactly 132 bytes"):
            decode_iq2_xxs(bytes(BLOCK_BYTES), (512,))


if __name__ == "__main__":
    unittest.main()
