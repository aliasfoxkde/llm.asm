#!/usr/bin/env python3
"""Tests for the baseline scalar C Inkling router-weight normalizer."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np


class RouterNormalizeTests(unittest.TestCase):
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
        cls.temporary = tempfile.TemporaryDirectory(prefix="inkling-router-normalize-")
        library_path = Path(cls.temporary.name) / "libinkling_router_normalize.so"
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
                str(cls.root / "shared/inkling_router_normalize.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        cls.library = ctypes.CDLL(str(library_path))
        cls.function = cls.library.inkling_router_normalize_f32
        cls.pointer = ctypes.POINTER(ctypes.c_float)
        cls.function.argtypes = [
            cls.pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            cls.pointer,
        ]
        cls.function.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def normalize(self, weights: np.ndarray, output: np.ndarray, epsilon: float = 1e-20) -> int:
        return self.function(  # type: ignore[no-any-return]
            weights.ctypes.data_as(self.pointer),
            weights.shape[0],
            weights.shape[1],
            epsilon,
            output.ctypes.data_as(self.pointer),
        )

    def test_matches_pinned_f64_sum_f32_denominator_and_division(self) -> None:
        weights = np.arange(1, 65, dtype=np.float32).reshape(8, 8) / 128
        output = np.full_like(weights, -1)
        self.assertEqual(self.normalize(weights, output), 0)
        sums = np.sum(weights.astype(np.float64), axis=1).astype(np.float32)
        denominator = sums * np.float32(1) + np.float32(1e-20)
        expected = weights / denominator[:, None]
        np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))

    def test_rejects_invalid_dimensions_alias_and_epsilon_without_writes(self) -> None:
        values = np.array([[0.25, 0.75]], dtype=np.float32)
        output = np.array([[-3.0, -4.0]], dtype=np.float32)
        self.assertEqual(
            self.function(
                values.ctypes.data_as(self.pointer),
                0,
                2,
                1e-20,
                output.ctypes.data_as(self.pointer),
            ),
            1,
        )
        self.assertEqual(self.normalize(values, values), 1)
        self.assertEqual(self.normalize(values, output, 0.0), 1)
        np.testing.assert_array_equal(output, [[-3.0, -4.0]])

    def test_nonfinite_and_negative_weights_fail_atomically(self) -> None:
        values = np.array([[0.25, np.nan]], dtype=np.float32)
        output = np.array([[-3.0, -4.0]], dtype=np.float32)
        self.assertEqual(self.normalize(values, output), 3)
        values[0, 1] = -0.25
        self.assertEqual(self.normalize(values, output), 3)
        np.testing.assert_array_equal(output, [[-3.0, -4.0]])


if __name__ == "__main__":
    unittest.main()
