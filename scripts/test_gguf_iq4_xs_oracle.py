#!/usr/bin/env python3
"""Compare IQ4_XS decoder against a separately compiled C fixture oracle."""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from gguf_iq4_xs import BLOCK_BYTES, decode_iq4_xs

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq4_xs_upstream_oracle.c"


class IQ4XSOracleTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    tmp: Any

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        so = Path(cls.tmp.name) / "oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(so)], check=True
        )
        cls.oracle = ctypes.CDLL(str(so)).ggml_iq4_xs_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, raw, nblocks):
        got = decode_iq4_xs(raw, (nblocks * 256,))
        src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        dst = (ctypes.c_float * (nblocks * 256))()
        self.assertEqual(self.oracle(src, nblocks, dst), 0)
        np.testing.assert_array_equal(
            got.view(np.uint32), np.ctypeslib.as_array(dst).view(np.uint32)
        )

    def test_table_hash(self):
        self.assertEqual(
            hashlib.sha256(
                np.array(
                    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                    dtype=np.int8,
                ).tobytes()
            ).hexdigest(),
            "61aa47540aa024b5d6ddaa839b84ffe59f3d5a349af5c6c7ffcb5e0474b46163",
        )

    def test_directed_scales_and_nibbles(self):
        raw = bytearray(BLOCK_BYTES)
        raw[:2] = bytes.fromhex("003c")
        raw[2:4] = (0xE4E4).to_bytes(2, "little")
        raw[4:8] = bytes.fromhex("10325476")
        raw[8:] = bytes(range(128))
        self.check(bytes(raw), 1)

    def test_seeded_multiblock(self):
        rng = np.random.default_rng(2304)
        raw = bytearray(rng.integers(0, 256, 4 * BLOCK_BYTES, dtype=np.uint8).tobytes())
        for i in range(4):
            raw[i * BLOCK_BYTES : i * BLOCK_BYTES + 2] = b"\x00\x3c"
        self.check(bytes(raw), 4)

    def test_zero_and_negative_scales(self):
        raw = bytearray(2 * BLOCK_BYTES)
        raw[2:4] = (0xAAAA).to_bytes(2, "little")
        raw[BLOCK_BYTES : BLOCK_BYTES + 2] = bytes.fromhex("00bc")
        self.check(bytes(raw), 2)

    def test_invalid_shapes_lengths(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_iq4_xs(b"", (0,))
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            decode_iq4_xs(b"", (255,))
        with self.assertRaisesRegex(ValueError, "exactly"):
            decode_iq4_xs(bytes(BLOCK_BYTES - 1), (256,))


if __name__ == "__main__":
    unittest.main()
