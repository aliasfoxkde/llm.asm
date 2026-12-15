#!/usr/bin/env python3
"""Tests for the checked baseline F32 residual addition operator."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np


class ResidualAddTests(unittest.TestCase):
    argtypes: list[Any]
    function: Any
    library: Any
    pointer: Any
    restype: Any
    temporary: Any

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[1]
        cls.temporary = tempfile.TemporaryDirectory(prefix="inkling-residual-add-")
        library_path = Path(cls.temporary.name) / "libinkling_residual_add.so"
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
                str(root / "shared/inkling_residual_add.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        cls.library = ctypes.CDLL(str(library_path))
        cls.function = cls.library.inkling_residual_add_f32
        cls.pointer = ctypes.POINTER(ctypes.c_float)
        cls.function.argtypes = [cls.pointer, cls.pointer, ctypes.c_uint64, cls.pointer]
        cls.function.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def add(self, left: np.ndarray, right: np.ndarray, output: np.ndarray) -> int:
        return self.function(  # type: ignore[no-any-return]
            left.ctypes.data_as(self.pointer),
            right.ctypes.data_as(self.pointer),
            left.size,
            output.ctypes.data_as(self.pointer),
        )

    def test_f32_add_matches_independent_f64_rounded_reference(self) -> None:
        left = np.array([0.1, -1000.5, 1e-20, 3.25], dtype=np.float32)
        right = np.array([0.2, 999.25, 2e-20, -1.5], dtype=np.float32)
        output = np.full_like(left, -7.0)
        self.assertEqual(self.add(left, right, output), 0)
        expected = (left.astype(np.float64) + right.astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))

    def test_invalid_alias_and_nonfinite_fail_without_writes(self) -> None:
        left = np.array([1.0, 2.0], dtype=np.float32)
        right = np.array([3.0, 4.0], dtype=np.float32)
        output = np.array([-5.0, -6.0], dtype=np.float32)
        self.assertEqual(
            self.function(
                left.ctypes.data_as(self.pointer),
                right.ctypes.data_as(self.pointer),
                0,
                output.ctypes.data_as(self.pointer),
            ),
            1,
        )
        self.assertEqual(self.add(left, right, left), 1)
        right[1] = np.inf
        self.assertEqual(self.add(left, right, output), 3)
        np.testing.assert_array_equal(output, [-5.0, -6.0])

    def test_overflowed_result_fails_atomically(self) -> None:
        left = np.array([np.finfo(np.float32).max], dtype=np.float32)
        right = np.array([np.finfo(np.float32).max], dtype=np.float32)
        output = np.array([-9.0], dtype=np.float32)
        self.assertEqual(self.add(left, right, output), 3)
        np.testing.assert_array_equal(output, [-9.0])


if __name__ == "__main__":
    unittest.main()
