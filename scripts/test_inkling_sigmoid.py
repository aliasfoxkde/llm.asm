#!/usr/bin/env python3
"""Test the baseline C F32 sigmoid operator's values and failure behavior."""

from __future__ import annotations

import ctypes
import math
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np


class SigmoidTests(unittest.TestCase):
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
        cls.temporary = tempfile.TemporaryDirectory(prefix="inkling-sigmoid-test-")
        library_path = Path(cls.temporary.name) / "libinkling_sigmoid.so"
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
                str(cls.root / "shared/inkling_sigmoid.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        cls.library = ctypes.CDLL(str(library_path))
        cls.function = cls.library.inkling_sigmoid_f32_apply
        cls.pointer = ctypes.POINTER(ctypes.c_float)
        cls.function.argtypes = [cls.pointer, ctypes.c_uint64, cls.pointer]
        cls.function.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_pinned_sigmoid_expression(self) -> None:
        values = np.array([-8.0, -1.0, 0.0, 1.0, 8.0], dtype=np.float32)
        output = np.full_like(values, -1.0)
        status = self.function(
            values.ctypes.data_as(self.pointer), values.size, output.ctypes.data_as(self.pointer)
        )
        expected = np.array([1.0 / (1.0 + math.exp(-float(x))) for x in values])
        self.assertEqual(status, 0)
        self.assertLessEqual(float(np.max(np.abs(output - expected))), 1e-7)

    def test_nonfinite_and_overlap_fail_without_writing(self) -> None:
        values = np.array([np.nan, 2.0], dtype=np.float32)
        output = np.array([-3.0, -4.0], dtype=np.float32)
        status = self.function(
            values.ctypes.data_as(self.pointer), values.size, output.ctypes.data_as(self.pointer)
        )
        self.assertEqual(status, 3)
        np.testing.assert_array_equal(output, [-3.0, -4.0])
        status = self.function(
            values.ctypes.data_as(self.pointer), values.size, values.ctypes.data_as(self.pointer)
        )
        self.assertEqual(status, 1)


if __name__ == "__main__":
    unittest.main()
