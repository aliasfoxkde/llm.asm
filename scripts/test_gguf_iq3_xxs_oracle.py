#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the standalone IQ3_XXS decoder."""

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
from gguf_iq3_xxs import BLOCK_BYTES, IQ3XXS_GRID, KSIGNS_IQ2XS, decode_iq3_xxs

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq3_xxs_upstream_oracle.c"
GRID_SHA256 = "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d"
SIGNS_SHA256 = "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31"


class IQ3XXSDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    tmp: Any

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="iq3-xxs-oracle-")
        so = Path(cls.tmp.name) / "oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(so)], check=True
        )
        cls.oracle = ctypes.CDLL(str(so)).ggml_iq3_xxs_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare(self, raw, nblocks):
        actual = decode_iq3_xxs(raw, (nblocks, 256)).reshape(-1)
        source = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        expected = (ctypes.c_float * (nblocks * 256))()
        self.assertEqual(self.oracle(source, nblocks, expected), 0)
        np.testing.assert_array_equal(
            actual.view(np.uint32), np.ctypeslib.as_array(expected).view(np.uint32)
        )
        return actual

    def test_pinned_tables(self):
        self.assertEqual(len(IQ3XXS_GRID), 256)
        self.assertEqual(len(KSIGNS_IQ2XS), 128)
        self.assertEqual(
            hashlib.sha256(struct.pack("<256I", *IQ3XXS_GRID)).hexdigest(), GRID_SHA256
        )
        self.assertEqual(hashlib.sha256(bytes(KSIGNS_IQ2XS)).hexdigest(), SIGNS_SHA256)

    def test_grid_indices_signs_and_nibble_multiplier(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[2:66] = bytes((i * 13) & 255 for i in range(64))
        raw[66:98] = bytes([0x81, 0x01, 0xFF, 0x70]) * 8
        out = self.compare(bytes(raw), 1)
        self.assertTrue(np.any(out < 0))
        self.assertTrue(np.any(out > 0))
        self.assertEqual(out[0], -15.0)

    def test_seeded_multiblock_including_half_scales(self):
        rng = np.random.default_rng(20261204)
        raw = bytearray(rng.integers(0, 256, 7 * BLOCK_BYTES, dtype=np.uint8).tobytes())
        for i, h in enumerate(("003c", "00b8", "0034", "00bc", "0000", "0001", "7bff")):
            raw[i * BLOCK_BYTES : i * BLOCK_BYTES + 2] = bytes.fromhex(h)
        self.compare(bytes(raw), 7)

    def test_zero_block_and_negative_half_scale(self):
        raw = bytearray(2 * BLOCK_BYTES)
        raw[BLOCK_BYTES : BLOCK_BYTES + 2] = bytes.fromhex("00b8")
        raw[BLOCK_BYTES + 66 : BLOCK_BYTES + 98] = bytes(range(32))
        out = self.compare(bytes(raw), 2)
        np.testing.assert_array_equal(out[:256], np.zeros(256, dtype=np.float32))
        self.assertTrue(np.any(out[256:] < 0))

    def test_bad_shapes_and_payload_lengths(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_iq3_xxs(bytes(BLOCK_BYTES), (0, 256))
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_iq3_xxs(bytes(BLOCK_BYTES), (255,))
        with self.assertRaisesRegex(ValueError, "exactly 98 bytes"):
            decode_iq3_xxs(bytes(BLOCK_BYTES + 1), (256,))
        with self.assertRaisesRegex(ValueError, "exactly 196 bytes"):
            decode_iq3_xxs(bytes(BLOCK_BYTES), (512,))


if __name__ == "__main__":
    unittest.main()
