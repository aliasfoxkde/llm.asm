#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the standalone IQ3_S decoder."""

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
from gguf_iq3_s import BLOCK_BYTES, IQ3S_GRID, decode_iq3_s

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq3_s_upstream_oracle.c"
GRID_SHA256 = "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"


class IQ3SDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="iq3-s-oracle-")
        library = Path(cls.tempdir.name) / "libiq3_s_oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(SOURCE), "-o", str(library)],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(library)).ggml_iq3_s_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def assert_matches_oracle(self, raw: bytes, nblocks: int) -> np.ndarray:
        actual = decode_iq3_s(raw, (nblocks, 256)).reshape(-1)
        source = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        expected = (ctypes.c_float * (nblocks * 256))()
        self.assertEqual(self.oracle(source, nblocks, expected), 0)
        np.testing.assert_array_equal(
            actual.view(np.uint32), np.ctypeslib.as_array(expected).view(np.uint32)
        )
        return np.asarray(actual)

    def test_source_codebook_is_complete_and_pinned(self):
        packed = struct.pack("<512I", *IQ3S_GRID)
        self.assertEqual(len(IQ3S_GRID), 512)
        self.assertEqual(hashlib.sha256(packed).hexdigest(), GRID_SHA256)

    def test_qh_ninth_index_bit_signs_and_both_scale_nibbles(self):
        block = bytearray(BLOCK_BYTES)
        block[:2] = bytes.fromhex("003c")  # d = 1
        block[2] = 0  # first grid index low byte
        block[66] = 1  # selects grid index 256 through the ninth bit
        block[74] = 0b10100101
        block[106] = 0x21  # first 32 values use scale 1; next 32 use scale 2
        values = self.assert_matches_oracle(bytes(block), 1)
        grid = struct.unpack("<4B", struct.pack("<I", IQ3S_GRID[256]))
        self.assertEqual(
            values[:4].tolist(),
            [float(x * 3 * (-1 if block[74] & (1 << i) else 1)) for i, x in enumerate(grid)],
        )
        self.assertNotEqual(values[0], values[32])
        self.assertTrue(np.any(values < 0))

    def test_seeded_multiblock_python_matches_compiled_oracle_bitwise(self):
        rng = np.random.default_rng(20261204)
        raw = bytearray(rng.integers(0, 256, 5 * BLOCK_BYTES, dtype=np.uint8).tobytes())
        for ib, half in enumerate(("003c", "00b8", "0034", "00bc", "0040")):
            raw[ib * BLOCK_BYTES : ib * BLOCK_BYTES + 2] = bytes.fromhex(half)
        self.assert_matches_oracle(bytes(raw), 5)

    def test_vectorized_unaligned_batch_matches_compiled_oracle_bitwise(self):
        rng = np.random.default_rng(20261205)
        nblocks = 257
        raw = bytearray(rng.integers(0, 256, nblocks * BLOCK_BYTES, dtype=np.uint8).tobytes())
        scales = ("003c", "00b8", "0034", "00bc", "0040")
        for ib in range(nblocks):
            raw[ib * BLOCK_BYTES : ib * BLOCK_BYTES + 2] = bytes.fromhex(scales[ib % len(scales)])
        self.assert_matches_oracle(bytes(raw), nblocks)

    def test_zero_block_and_negative_scale(self):
        raw = bytearray(2 * BLOCK_BYTES)
        raw[BLOCK_BYTES : BLOCK_BYTES + 2] = bytes.fromhex("00b8")
        raw[BLOCK_BYTES + 106 : BLOCK_BYTES + 110] = bytes((0x10, 0x32, 0x54, 0x76))
        values = self.assert_matches_oracle(bytes(raw), 2)
        np.testing.assert_array_equal(values[:256], np.zeros(256, dtype=np.float32))
        self.assertTrue(np.any(values[256:] < 0))

    def test_invalid_shapes_and_payload_lengths(self):
        raw = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_iq3_s(raw, (0, 256))
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_iq3_s(raw, (255,))
        with self.assertRaisesRegex(ValueError, "exactly 110 bytes"):
            decode_iq3_s(raw + bytes([0]), (256,))
        with self.assertRaisesRegex(ValueError, "exactly 220 bytes"):
            decode_iq3_s(raw, (2, 256))


if __name__ == "__main__":
    unittest.main()
