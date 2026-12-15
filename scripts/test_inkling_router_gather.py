#!/usr/bin/env python3
"""Test baseline C indexed gathering of Inkling router probabilities."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np


class RouterGatherTests(unittest.TestCase):
    argtypes: list[Any]
    float_pointer: Any
    function: Any
    index_pointer: Any
    library: Any
    restype: Any
    root: Any
    temporary: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.temporary = tempfile.TemporaryDirectory(prefix="inkling-router-gather-test-")
        library_path = Path(cls.temporary.name) / "libinkling_router_gather.so"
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
                str(cls.root / "shared/inkling_router_gather.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        cls.library = ctypes.CDLL(str(library_path))
        cls.function = cls.library.inkling_router_gather_f32
        cls.float_pointer = ctypes.POINTER(ctypes.c_float)
        cls.index_pointer = ctypes.POINTER(ctypes.c_int32)
        cls.function.argtypes = [
            cls.float_pointer,
            cls.index_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            cls.float_pointer,
        ]
        cls.function.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def gather(self, probabilities: np.ndarray, ids: np.ndarray, output: np.ndarray) -> int:
        return self.function(  # type: ignore[no-any-return]
            probabilities.ctypes.data_as(self.float_pointer),
            ids.ctypes.data_as(self.index_pointer),
            probabilities.shape[0],
            probabilities.shape[1],
            ids.shape[1],
            output.ctypes.data_as(self.float_pointer),
        )

    def test_gathers_selected_values_in_row_and_topk_order(self) -> None:
        probabilities = np.array([[0.1, 0.2, 0.3, 0.4], [0.8, 0.7, 0.6, 0.5]], dtype=np.float32)
        ids = np.array([[3, 1], [2, 0]], dtype=np.int32)
        output = np.full((2, 2), -1.0, dtype=np.float32)
        self.assertEqual(self.gather(probabilities, ids, output), 0)
        expected = np.array([[0.4, 0.2], [0.6, 0.8]], dtype=np.float32)
        np.testing.assert_array_equal(output, expected)

    def test_nonfinite_and_out_of_range_failures_preserve_output(self) -> None:
        ids = np.array([[1, 0]], dtype=np.int32)
        output = np.array([[-5.0, -6.0]], dtype=np.float32)
        probabilities = np.array([[0.25, np.nan]], dtype=np.float32)
        self.assertEqual(self.gather(probabilities, ids, output), 3)
        np.testing.assert_array_equal(output, [[-5.0, -6.0]])
        probabilities[0, 1] = 0.75
        ids[0, 1] = 2
        self.assertEqual(self.gather(probabilities, ids, output), 4)
        np.testing.assert_array_equal(output, [[-5.0, -6.0]])

    def test_invalid_dimensions_and_aliasing_fail_without_writes(self) -> None:
        probabilities = np.array([[0.25, 0.75]], dtype=np.float32)
        ids = np.array([[0, 1]], dtype=np.int32)
        output = np.array([[-3.0, -4.0]], dtype=np.float32)
        status = self.function(
            probabilities.ctypes.data_as(self.float_pointer),
            ids.ctypes.data_as(self.index_pointer),
            1,
            2,
            3,
            output.ctypes.data_as(self.float_pointer),
        )
        self.assertEqual(status, 1)
        np.testing.assert_array_equal(output, [[-3.0, -4.0]])
        status = self.function(
            probabilities.ctypes.data_as(self.float_pointer),
            ids.ctypes.data_as(self.index_pointer),
            1,
            2,
            2,
            probabilities.ctypes.data_as(self.float_pointer),
        )
        self.assertEqual(status, 1)
        np.testing.assert_array_equal(probabilities, [[0.25, 0.75]])


if __name__ == "__main__":
    unittest.main()
