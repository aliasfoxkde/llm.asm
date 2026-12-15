#!/usr/bin/env python3
"""Compare the Python GGUF decoder to an independent compiled C oracle."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from gguf_q2_to_asmbin import GGML_Q8_0, GGUF

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/q8_0_upstream_oracle.c"


class Q8OracleParityTest(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="q8-oracle-")
        library = Path(cls.tempdir.name) / "libq8_oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(SOURCE), "-o", str(library)],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(library)).ggml_q8_0_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_python_decoder_matches_compiled_pinned_formula(self) -> None:
        blocks = []
        for scale in ("003c", "0038", "0040"):
            codes = [((index * 17 + 29) % 256) for index in range(32)]
            blocks.append(bytes.fromhex(scale) + bytes(codes))
        raw = b"".join(blocks)

        reader = GGUF.__new__(GGUF)
        import io

        reader.f = io.BytesIO(raw)
        reader.tensors = {
            "fixture": {"shape": (3, 32), "type": GGML_Q8_0, "start": 0, "nbytes": len(raw)}
        }
        python_values = reader.read_f32("fixture").reshape(-1)

        input_array = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        output_array = (ctypes.c_float * 96)()
        self.assertEqual(self.oracle(input_array, 3, output_array), 0)
        c_values = np.ctypeslib.as_array(output_array)
        np.testing.assert_array_equal(python_values, c_values)


if __name__ == "__main__":
    unittest.main()
