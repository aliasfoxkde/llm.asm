"""Deterministic tests for weighted, selection-ordered MoE aggregation."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class AggregateTests(unittest.TestCase):
    aggregate: Any
    argtypes: list[Any]
    lib: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="inkling-moe-aggregate-")
        library = Path(cls.tempdir.name) / "libaggregate.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-fno-tree-vectorize",
                "-march=x86-64",
                "-mno-avx",
                "-mno-avx2",
                "-mno-fma",
                "-mno-f16c",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(ROOT / "shared/inkling_moe_aggregate.c"),
                "-lm",
                "-o",
                str(library),
            ],
            check=True,
        )
        cls.lib = ctypes.CDLL(str(library))
        cls.aggregate = cls.lib.inkling_moe_weighted_aggregate
        cls.aggregate.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.aggregate.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def call_api(
        self,
        values: np.ndarray,
        weights: np.ndarray,
        ids: np.ndarray,
        output: np.ndarray,
        experts: int = 7,
    ) -> int:
        return self.aggregate(  # type: ignore[no-any-return]
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ids.shape[0],
            ids.shape[1],
            experts,
            values.shape[2],
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def test_weighting_and_reduction_follow_token_selection_order(self) -> None:
        rng = np.random.default_rng(256)
        values = rng.normal(size=(3, 4, 19)).astype(np.float32)
        weights = rng.normal(size=(3, 4)).astype(np.float32)
        ids = np.array([[4, 1, 6, 0], [2, 5, 3, 1], [6, 0, 2, 4]], dtype=np.int32)
        output = np.empty((3, 19), dtype=np.float32)
        self.assertEqual(self.call_api(values, weights, ids, output), 0)
        weighted = (values * weights[:, :, None]).astype(np.float32)
        expected = weighted[:, 0, :].copy()
        for selection in range(1, 4):
            expected = np.add(expected, weighted[:, selection, :], dtype=np.float32)
        self.assertEqual(output.tobytes(), expected.tobytes())

    def test_inactive_route_is_skipped_and_empty_token_is_zero(self) -> None:
        values = np.array([[[1.0, -2.0], [5.0, 6.0]], [[8.0, 9.0], [7.0, 4.0]]], dtype=np.float32)
        weights = np.array([[3.0, 4.0], [1.0, 2.0]], dtype=np.float32)
        ids = np.array([[2, -1], [-1, -1]], dtype=np.int32)
        output = np.full((2, 2), 99.0, dtype=np.float32)
        self.assertEqual(self.call_api(values, weights, ids, output), 0)
        self.assertEqual(
            output.tobytes(), np.array([[3.0, -6.0], [0.0, 0.0]], np.float32).tobytes()
        )

    def test_invalid_ids_and_nonfinite_values_leave_output_unchanged(self) -> None:
        values = np.ones((1, 2, 3), dtype=np.float32)
        weights = np.ones((1, 2), dtype=np.float32)
        ids = np.array([[0, 7]], dtype=np.int32)
        output = np.full((1, 3), 13.0, dtype=np.float32)
        before = output.tobytes()
        self.assertNotEqual(self.call_api(values, weights, ids, output), 0)
        self.assertEqual(output.tobytes(), before)
        ids[:] = 0
        values[0, 1, 0] = np.nan
        self.assertNotEqual(self.call_api(values, weights, ids, output), 0)
        self.assertEqual(output.tobytes(), before)

    def test_overflow_during_weighting_or_reduction_fails_without_writing(self) -> None:
        values = np.full((1, 2, 1), np.finfo(np.float32).max, dtype=np.float32)
        weights = np.ones((1, 2), dtype=np.float32)
        ids = np.array([[0, 1]], dtype=np.int32)
        output = np.full((1, 1), 17.0, dtype=np.float32)
        before = output.tobytes()
        self.assertNotEqual(self.call_api(values, weights, ids, output), 0)
        self.assertEqual(output.tobytes(), before)
        weights[:] = 2.0
        ids[:] = 0
        self.assertNotEqual(self.call_api(values, weights, ids, output), 0)
        self.assertEqual(output.tobytes(), before)


if __name__ == "__main__":
    unittest.main()
