"""Bind validated shared/inkling_*.c operators to a runtime dispatch layer.

IR-06: each operator is reachable through a single dispatch interface;
unsupported operator types fail closed before any partial write.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Self  # type: ignore[attr-defined]

# Operator types used by the execution plan, mapped to their C source files.
# Operators without a validated C implementation are not listed and fail closed.
_OPERATOR_SOURCES: dict[str, list[str]] = {
    "clip": ["inkling_rcur_clip.c"],
    "conv1d": ["inkling_conv.c", "inkling_state.c"],
    "matmul": ["inkling_f32_matvec.c", "inkling_f32_matvec_avx2.c"],
    "mix": ["inkling_state_mix.c", "inkling_state_mix_avx2.c"],
    "residual": ["inkling_residual_add.c"],
    "rmsnorm": ["inkling_norm.c"],
    "router": ["inkling_router_normalize.c"],
    "expert_ffn": ["inkling_situ.c"],
}

_COMPILE_FLAGS = [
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
    "-lm",
]


@dataclass(frozen=True)
class OperatorBinding:
    """A bound C operator with its ctypes function and argument types."""

    operator_type: str
    function: ctypes._FuncPointer
    source_file: str


class InklingOperatorDispatch:
    """Dispatch layer binding validated C operators to runtime execution."""

    def __init__(self, root: Path):
        self._root = root
        self._temporary = tempfile.TemporaryDirectory(prefix="inkling-dispatch-")
        self._bindings: dict[str, OperatorBinding] = {}
        self._closed = False

    def _compile(self, source_files: list[str]) -> ctypes.CDLL:
        """Compile C operator source files and return the loaded library."""
        library_path = Path(self._temporary.name) / f"lib{source_files[0].replace('.c', '')}.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                *_COMPILE_FLAGS,
                "-I",
                str(self._root / "shared"),
                *[str(self._root / "shared" / source_file) for source_file in source_files],
                "-o",
                str(library_path),
            ],
            check=True,
        )
        return ctypes.CDLL(str(library_path))

    def bind(self, operator_type: str) -> OperatorBinding:
        """Bind a C operator by type. Fails closed on unsupported types."""
        if self._closed:
            raise ValueError("dispatch is closed")
        if operator_type not in _OPERATOR_SOURCES:
            raise ValueError(f"unsupported operator type: {operator_type}")
        if operator_type in self._bindings:
            return self._bindings[operator_type]
        source_files = _OPERATOR_SOURCES[operator_type]
        library = self._compile(source_files)
        binding = OperatorBinding(
            operator_type=operator_type,
            function=getattr(library, _FUNCTION_NAMES[operator_type]),
            source_file=source_files[0],
        )
        self._bindings[operator_type] = binding
        return binding

    def list_operators(self) -> list[str]:
        """List all supported operator types."""
        return sorted(_OPERATOR_SOURCES.keys())

    def close(self) -> None:
        """Close the dispatch and release resources."""
        if not self._closed:
            self._bindings.clear()
            self._temporary.cleanup()
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()


_FUNCTION_NAMES: dict[str, str] = {
    "clip": "inkling_rcur_clip_f32",
    "conv1d": "inkling_conv_apply",
    "matmul": "inkling_f32_matvec_apply",
    "mix": "inkling_state_mix_apply",
    "residual": "inkling_residual_add_f32",
    "rmsnorm": "inkling_norm_weight_apply",
    "router": "inkling_router_normalize_f32",
    "expert_ffn": "inkling_situ_activate",
}
