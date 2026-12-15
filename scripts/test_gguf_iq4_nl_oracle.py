#!/usr/bin/env python3
"""Synthetic and compiled-C parity tests for the isolated IQ4_NL block decoder."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from gguf_iq4_nl import BLOCK_BYTES, KVALUES_IQ4NL, decode_iq4_nl

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq4_nl_upstream_oracle.c"


class IQ4NLDecoderTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="iq4-nl-oracle-")
        library = Path(cls.tempdir.name) / "libiq4_nl_oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(SOURCE), "-o", str(library)],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(library)).ggml_iq4_nl_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_lookup_values_and_low_then_high_nibble_order(self) -> None:
        packed = bytes((i | ((15 - i) << 4)) for i in range(16))
        raw = bytes.fromhex("003c") + packed  # scale 1.0
        got = decode_iq4_nl(raw, (32,))
        expected = np.concatenate((KVALUES_IQ4NL, KVALUES_IQ4NL[::-1])).astype(np.float32)
        np.testing.assert_array_equal(got, expected)

    def test_multi_block_scale_and_order_match_compiled_oracle_bitwise(self) -> None:
        rng = np.random.default_rng(20261204)
        blocks = []
        for half_scale in ("003c", "0038", "0040", "00bc"):
            blocks.append(
                bytes.fromhex(half_scale) + rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
            )
        raw = b"".join(blocks)
        python_values = decode_iq4_nl(raw, (4, 32)).reshape(-1)
        input_array = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        output_array = (ctypes.c_float * 128)()
        self.assertEqual(self.oracle(input_array, 4, output_array), 0)
        np.testing.assert_array_equal(
            python_values.view(np.uint32), np.ctypeslib.as_array(output_array).view(np.uint32)
        )

    def test_shape_and_payload_sizes_are_checked(self) -> None:
        one_block = bytes(BLOCK_BYTES)
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            decode_iq4_nl(one_block, (31,))
        with self.assertRaisesRegex(ValueError, "positive"):
            decode_iq4_nl(one_block, (0, 32))
        with self.assertRaisesRegex(ValueError, "exactly 18 bytes"):
            decode_iq4_nl(one_block + b"\\x00", (32,))
        with self.assertRaisesRegex(ValueError, "exactly 36 bytes"):
            decode_iq4_nl(one_block, (64,))


if __name__ == "__main__":
    unittest.main()
