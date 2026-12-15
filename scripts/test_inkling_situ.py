"""Tests for the baseline-safe scalar Inkling SITU operator."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "shared/inkling_situ.c"


class SituTests(unittest.TestCase):
    activate: Any
    argtypes: list[Any]
    lib: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="inkling-situ-")
        library = Path(cls.tempdir.name) / "libinkling_situ.so"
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
                "-mno-avx",
                "-mno-avx2",
                "-mno-fma",
                "-mno-f16c",
                "-shared",
                "-fPIC",
                str(SOURCE),
                "-lm",
                "-o",
                str(library),
            ],
            check=True,
        )
        cls.lib = ctypes.CDLL(str(library))
        cls.activate = cls.lib.inkling_situ_activate
        cls.activate.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.activate.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_multiple_vectors_match_independent_f32_formula(self) -> None:
        rng = np.random.default_rng(20261206)
        width = 1152
        vectors = 12
        merged = rng.normal(0.0, 1.3, size=(vectors, 2 * width)).astype(np.float32)
        result = np.empty((vectors, width), dtype=np.float32)
        self.assertEqual(
            self.activate(
                merged.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vectors,
                width,
                4.0,
                25.0,
                result.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ),
            0,
        )

        gate, up = merged[:, :width], merged[:, width:]
        gate_activation = (
            4.0
            * np.tanh(gate / np.float32(4.0)).astype(np.float32)
            / (1.0 + np.exp(-gate).astype(np.float32))
        ).astype(np.float32)
        up_activation = (25.0 * np.tanh(up / np.float32(25.0))).astype(np.float32)
        expected = (gate_activation * up_activation).astype(np.float32)
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=2e-6)

    def test_zero_linear_beta_keeps_unbounded_up_branch(self) -> None:
        merged = np.array([[1.0, -2.0, 3.0, -4.0]], dtype=np.float32)
        result = np.empty(2, dtype=np.float32)
        status = self.activate(
            merged.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            2,
            4.0,
            0.0,
            result.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.assertEqual(status, 0)
        gate = merged[0, :2]
        expected = (4.0 * np.tanh(gate / 4.0) / (1.0 + np.exp(-gate))) * merged[0, 2:]
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_invalid_parameters_and_nonfinite_input_fail_closed(self) -> None:
        merged = np.ones(4, dtype=np.float32)
        output = np.empty(2, dtype=np.float32)
        args = (
            merged.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            2,
            4.0,
            25.0,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.assertNotEqual(self.activate(*args[:3], 0.0, args[4], args[5]), 0)
        self.assertNotEqual(self.activate(*args[:3], 4.0, -1.0, args[5]), 0)
        merged[0] = np.nan
        self.assertNotEqual(self.activate(*args), 0)
        self.assertNotEqual(self.activate(None, 1, 2, 4.0, 25.0, args[5]), 0)


if __name__ == "__main__":
    unittest.main()
