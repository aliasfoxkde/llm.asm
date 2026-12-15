"""Load the baseline C top-k operator for validation harnesses."""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Self  # type: ignore[attr-defined]

import numpy as np


class InklingTopK:
    def __init__(self, root: Path):
        self._temporary = tempfile.TemporaryDirectory(prefix="inkling-topk-")
        library_path = Path(self._temporary.name) / "libinkling_topk.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-fno-tree-vectorize",
                "-fPIC",
                "-shared",
                "-march=x86-64",
                "-mno-avx",
                "-mno-avx2",
                "-mno-fma",
                "-I",
                str(root / "shared"),
                str(root / "shared/inkling_topk.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        self._library = ctypes.CDLL(str(library_path))
        self._function = self._library.inkling_topk_f32
        self._float_pointer = ctypes.POINTER(ctypes.c_float)
        self._index_pointer = ctypes.POINTER(ctypes.c_int32)
        self._function.argtypes = [
            self._float_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            self._index_pointer,
        ]
        self._function.restype = ctypes.c_int

    def select(self, scores: np.ndarray, k: int) -> np.ndarray:
        rows = np.ascontiguousarray(scores, dtype=np.float32)
        if rows.ndim != 2 or k <= 0 or k > rows.shape[1]:
            raise ValueError("top-k input shape or k is invalid")
        indices = np.empty((rows.shape[0], k), dtype=np.int32)
        status = self._function(
            rows.ctypes.data_as(self._float_pointer),
            rows.shape[0],
            rows.shape[1],
            k,
            indices.ctypes.data_as(self._index_pointer),
        )
        if status:
            raise ValueError(f"baseline C top-k rejected score rows: {status}")
        return indices

    def close(self) -> None:
        self._temporary.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()
