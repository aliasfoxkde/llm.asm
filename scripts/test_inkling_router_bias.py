#!/usr/bin/env python3
"""Test baseline C broadcast addition for Inkling expert-selection bias."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np


class RouterBiasTests(unittest.TestCase):
    argtypes: list[Any]
    function: Any
    library: Any
    pointer: Any
    restype: Any
    root: Any
    temporary: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.temporary = tempfile.TemporaryDirectory(prefix="inkling-router-bias-test-")
        library_path = Path(cls.temporary.name) / "libinkling_router_bias.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-fno-tree-vectorize",
                "-march=x86-64",
                "-mno-avx",
                "-mno-avx2",
                "-mno-fma",
                "-mno-f16c",
                "-fPIC",
                "-shared",
                str(cls.root / "shared/inkling_router_bias.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        cls.library = ctypes.CDLL(str(library_path))
        cls.function = cls.library.inkling_router_bias_add_f32
        cls.pointer = ctypes.POINTER(ctypes.c_float)
        cls.function.argtypes = [
            cls.pointer,
            cls.pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            cls.pointer,
        ]
        cls.function.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_broadcast_add_is_f32(self) -> None:
        probabilities = np.array([[0.25, 0.75], [0.5, 0.5]], dtype=np.float32)
        bias = np.array([0.125, -0.25], dtype=np.float32)
        output = np.full_like(probabilities, -1.0)
        status = self.function(
            probabilities.ctypes.data_as(self.pointer),
            bias.ctypes.data_as(self.pointer),
            2,
            2,
            output.ctypes.data_as(self.pointer),
        )
        expected = (probabilities + bias).astype(np.float32)
        self.assertEqual(status, 0)
        np.testing.assert_array_equal(output, expected)

    def test_invalid_input_and_overlap_preserve_output(self) -> None:
        probabilities = np.array([[np.nan, 0.5]], dtype=np.float32)
        bias = np.zeros(2, dtype=np.float32)
        output = np.array([[-3.0, -4.0]], dtype=np.float32)
        status = self.function(
            probabilities.ctypes.data_as(self.pointer),
            bias.ctypes.data_as(self.pointer),
            1,
            2,
            output.ctypes.data_as(self.pointer),
        )
        self.assertEqual(status, 3)
        np.testing.assert_array_equal(output, [[-3.0, -4.0]])
        status = self.function(
            bias.ctypes.data_as(self.pointer),
            bias.ctypes.data_as(self.pointer),
            1,
            2,
            bias.ctypes.data_as(self.pointer),
        )
        self.assertEqual(status, 1)


if __name__ == "__main__":
    unittest.main()
