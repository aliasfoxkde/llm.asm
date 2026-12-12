#!/usr/bin/env python3
"""Validate the experimental AVX2 BF16 batch8 path against pinned captures."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class TensorRange(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 2),
        ("tensor_byte_size", ctypes.c_uint64),
        ("first_row", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("row_payload", ctypes.POINTER(ctypes.c_uint16)),
    ]


def float_values(record: dict[str, str]) -> np.ndarray:
    return np.fromiter(
        (float.fromhex(value) for value in record["values_hex"].split(",")), dtype=np.float32
    )


def pointer(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def validate_tail_widths(candidate, oracle) -> list[int]:
    widths = [1, 2, 3, 4, 5, 7, 8, 9]
    pattern = np.asarray(
        [1.00390625, -2.0078125, 0.33325195, -0.125, 3.5, 0.0000612736, -0.75, 5.25, -1.125],
        dtype=np.float32,
    )
    weight_pattern = np.asarray([0x3F80, 0xBF80, 0x4000, 0x0080, 0x4040, 0x0001], dtype=np.uint16)
    for width in widths:
        rows = 3
        weights = np.resize(weight_pattern, rows * width)
        activations = np.resize(pattern, 8 * width).reshape(8, width)
        storage = (ctypes.c_uint16 * weights.size).from_buffer_copy(weights.tobytes())
        matrix = ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint16))
        view = TensorRange(
            30,
            2,
            (ctypes.c_uint64 * 2)(width, rows),
            rows * width * 2,
            0,
            rows,
            rows * width * 2,
            matrix,
        )
        guarded = np.full(8 * rows + 2, np.float32(79), dtype=np.float32)
        if candidate(ctypes.byref(view), pointer(activations), width, pointer(guarded)) != 0:
            raise AssertionError(f"AVX2 batch8 rejected tail width {width}")
        for token in range(8):
            expected = np.empty(rows, dtype=np.float32)
            if oracle(matrix, pointer(activations[token]), width, rows, pointer(expected)) != 0:
                raise AssertionError(f"grouped oracle rejected tail width {width}")
            start = token * rows
            if np.max(np.abs(guarded[start : start + rows] - expected)) > 2e-5:
                raise AssertionError(f"AVX2/oracle tail mismatch at width {width}")
        if not np.array_equal(guarded[-2:], np.asarray([79, 79], dtype=np.float32)):
            raise AssertionError(f"AVX2 batch8 overwrote guards at width {width}")
    return widths


def compile_library(destination: Path) -> None:
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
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
            "-Ishared",
            "shared/inkling_bf16_runtime.c",
            "shared/inkling_bf16_batch8_avx2.c",
            "scripts/reference/bf16_matvec_oracle.c",
            "build/inkling_bf16_matmul.o",
            "-lm",
            "-o",
            str(destination),
        ],
        cwd=ROOT,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--task", default="P1.354")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from verify_inkling_layer0_relative_projection_capture import parse

    _, records = parse(args.capture)
    activations = float_values(records["relative_projection_input"]).reshape(8, 2304)
    upstream = float_values(records["relative_projection_output"]).reshape(8, 384)
    weights = args.weight_payload.read_bytes()
    if len(weights) != 2304 * 384 * 2:
        raise ValueError("unexpected pinned BF16 weight payload size")

    temporary_context = (
        tempfile.TemporaryDirectory(prefix="inkling-bf16-avx2-") if args.runtime is None else None
    )
    if args.runtime is None:
        assert temporary_context is not None
        library_path = Path(temporary_context.name) / "libinkling_bf16_avx2_candidate.so"
        compile_library(library_path)
    else:
        library_path = args.runtime
    try:
        library = ctypes.CDLL(str(library_path))
        available = library.inkling_bf16_project_batch8_avx2_available
        available.restype = ctypes.c_int
        can_run = bool(available())
        candidate = library.inkling_bf16_project_batch8_avx2
        candidate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
        ]
        candidate.restype = ctypes.c_int
        sse2 = library.inkling_bf16_project_batch8_sse2
        sse2.argtypes = candidate.argtypes
        sse2.restype = ctypes.c_int
        staged = library.inkling_bf16_project_batch8_avx2_staged
        staged.argtypes = candidate.argtypes
        staged.restype = ctypes.c_int
        oracle = library.bf16_f32_project_range_grouped_oracle
        oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
        ]
        oracle.restype = ctypes.c_int
        storage = (ctypes.c_uint16 * (2304 * 384)).from_buffer_copy(weights)
        matrix = ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint16))
        descriptor = TensorRange(
            30, 2, (ctypes.c_uint64 * 2)(2304, 384), len(weights), 0, 384, len(weights), matrix
        )
        sse2_output = np.full((8, 384), np.nan, dtype=np.float32)
        result = candidate(
            ctypes.byref(descriptor),
            pointer(activations),
            2304,
            pointer(np.full(8 * 384 + 2, 91, dtype=np.float32)),
        )
        staged_result = staged(
            ctypes.byref(descriptor),
            pointer(activations),
            2304,
            pointer(np.full(8 * 384 + 2, 91, dtype=np.float32)),
        )
        if not can_run:
            if result != 2 or staged_result != 2:
                raise AssertionError("unsupported AVX2 candidate did not return status 2")
            if (
                sse2(ctypes.byref(descriptor), pointer(activations), 2304, pointer(sse2_output))
                != 0
            ):
                raise AssertionError("SSE2 fallback failed on an AVX2-unsupported host")
            if not np.isfinite(sse2_output).all():
                raise AssertionError("SSE2 fallback produced non-finite output")
            fallback_error = float(np.max(np.abs(sse2_output - upstream)))
            if fallback_error > 2e-4:
                raise AssertionError("SSE2 fallback exceeded upstream tolerance")
            report = {
                "task": args.task,
                "avx2_available": False,
                "unsupported_candidate_status": result,
                "unsupported_staged_candidate_status": staged_result,
                "sse2_fallback_passed": True,
                "candidate_executed": False,
                "outputs": int(sse2_output.size),
                "max_abs_error_vs_upstream": fallback_error,
            }
        else:
            guarded = np.full(8 * 384 + 2, np.float32(91), dtype=np.float32)
            if (
                candidate(ctypes.byref(descriptor), pointer(activations), 2304, pointer(guarded))
                != 0
            ):
                raise AssertionError("AVX2 candidate rejected pinned capture")
            if (
                sse2(ctypes.byref(descriptor), pointer(activations), 2304, pointer(sse2_output))
                != 0
            ):
                raise AssertionError("SSE2 batch8 reference failed")
            actual = guarded[:-2].reshape(8, 384)
            if not np.isfinite(actual).all() or not np.isfinite(sse2_output).all():
                raise AssertionError("candidate or SSE2 produced non-finite values")
            if not np.array_equal(guarded[-2:], np.array([91, 91], dtype=np.float32)):
                raise AssertionError("candidate overwrote output guards")
            max_reference_error = float(np.max(np.abs(actual - upstream)))
            max_sse2_error = float(np.max(np.abs(actual - sse2_output)))
            if max_reference_error > 2e-4 or max_sse2_error > 2e-4:
                raise AssertionError("AVX2 candidate exceeded the projection tolerance")
            tail_widths = validate_tail_widths(candidate, oracle)
            staged_guarded = np.full(8 * 384 + 2, np.float32(91), dtype=np.float32)
            if (
                staged(
                    ctypes.byref(descriptor), pointer(activations), 2304, pointer(staged_guarded)
                )
                != 0
            ):
                raise AssertionError("staged AVX2 candidate rejected pinned capture")
            staged_actual = staged_guarded[:-2].reshape(8, 384)
            staged_reference_error = float(np.max(np.abs(staged_actual - upstream)))
            staged_sse2_error = float(np.max(np.abs(staged_actual - sse2_output)))
            if staged_reference_error > 2e-4 or staged_sse2_error > 2e-4:
                raise AssertionError("staged AVX2 candidate exceeded projection tolerance")
            if not np.array_equal(staged_guarded[-2:], np.array([91, 91], dtype=np.float32)):
                raise AssertionError("staged AVX2 candidate overwrote output guards")
            staged_tail_widths = validate_tail_widths(staged, oracle)
            report = {
                "task": args.task,
                "avx2_available": True,
                "candidate_executed": True,
                "outputs": int(actual.size),
                "max_abs_error_vs_upstream": max_reference_error,
                "max_abs_error_vs_sse2": max_sse2_error,
                "guard_values_preserved": True,
                "synthetic_tail_widths": tail_widths,
                "synthetic_oracle_tolerance": 2e-5,
                "staged_max_abs_error_vs_upstream": staged_reference_error,
                "staged_max_abs_error_vs_sse2": staged_sse2_error,
                "staged_guard_values_preserved": True,
                "staged_synthetic_tail_widths": staged_tail_widths,
            }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        if temporary_context is not None:
            temporary_context.cleanup()


if __name__ == "__main__":
    main()
