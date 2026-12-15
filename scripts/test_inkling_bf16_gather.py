#!/usr/bin/env python3
"""Deterministic tests for the baseline-safe Inkling BF16 row gather."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
U64_MAX = (1 << 64) - 1
U32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
U16 = np.ctypeslib.ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS")
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def build_library(directory: Path) -> ctypes.CDLL:
    object_file = directory / "inkling_bf16_gather.o"
    library_file = directory / "libinkling_bf16_gather.so"
    subprocess.run(
        [
            "nasm",
            "-f",
            "elf64",
            "-Ishared/",
            "shared/inkling_bf16_gather.asm",
            "-o",
            str(object_file),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            "cc",
            "-shared",
            "-Wl,-z,noexecstack",
            str(object_file),
            "-o",
            str(library_file),
        ],
        check=True,
    )
    subprocess.run(
        [
            "python3",
            "scripts/audit_isa.py",
            "--no-avx",
            str(library_file),
        ],
        cwd=ROOT,
        check=True,
    )
    library = ctypes.CDLL(str(library_file))
    function = library.inkling_bf16_gather_rows
    function.argtypes = [
        U16,
        ctypes.c_uint64,
        ctypes.c_uint64,
        U32,
        ctypes.c_uint64,
        F32,
    ]
    function.restype = ctypes.c_int
    return library


class Bf16GatherTests(unittest.TestCase):
    gather: Any
    library: Any
    temp: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory(prefix="inkling-bf16-gather-")
        cls.library = build_library(Path(cls.temp.name))
        cls.gather = cls.library.inkling_bf16_gather_rows

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_gathers_rows_and_widens_bits_exactly(self) -> None:
        rng = np.random.default_rng(0xBF16)
        for width in (1, 7, 8, 9, 2304):
            with self.subTest(width=width):
                tensor = rng.integers(
                    0,
                    1 << 16,
                    size=(5, width),
                    dtype=np.uint32,
                ).astype(np.uint16)
                tensor[0, : min(width, 6)] = np.array(
                    [0x0000, 0x8000, 0x0001, 0x7F80, 0xFF80, 0x7FC1][: min(width, 6)],
                    dtype=np.uint16,
                )
                ids = np.array([4, 0, 2], dtype=np.uint32)
                output = np.full((ids.size, width), np.nan, dtype=np.float32)
                status = self.gather(
                    tensor.reshape(-1),
                    5,
                    width,
                    ids,
                    ids.size,
                    output.reshape(-1),
                )
                expected = tensor[ids].astype(np.uint32) << np.uint32(16)
                self.assertEqual(status, 0)
                self.assertEqual(output.tobytes(), expected.view(np.float32).tobytes())

    def test_invalid_id_rejects_before_writing(self) -> None:
        tensor = np.arange(32, dtype=np.uint16)
        ids = np.array([1, 4], dtype=np.uint32)
        output = np.full(8, 123.0, dtype=np.float32)
        self.assertEqual(self.gather(tensor, 4, 4, ids, 2, output), 3)
        self.assertEqual(output.tobytes(), np.full(8, 123.0, dtype=np.float32).tobytes())

    def test_bad_dimensions_and_overflow_reject(self) -> None:
        tensor = np.zeros(16, dtype=np.uint16)
        ids = np.array([0], dtype=np.uint32)
        output = np.full(4, 77.0, dtype=np.float32)
        self.assertEqual(self.gather(tensor, 4, 4, ids, 0, output), 1)
        self.assertEqual(self.gather(tensor, U64_MAX // 2 + 1, 1, ids, 1, output), 2)
        self.assertEqual(self.gather(tensor, 1 << 63, 2, ids, 1, output), 2)
        self.assertEqual(output.tobytes(), np.full(4, 77.0, dtype=np.float32).tobytes())


if __name__ == "__main__":
    unittest.main()
