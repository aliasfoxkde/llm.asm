#!/usr/bin/env python3
"""Verify the hand-written NASM AVX2 projection against C and pinned outputs."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from verify_inkling_bf16_avx2_candidate import TensorRange, float_values, pointer
from verify_inkling_layer0_relative_projection_capture import parse


def check_tails(kernel, oracle) -> list[int]:
    widths = [1, 2, 3, 4, 5, 7, 8, 9]
    activations_pattern = np.asarray(
        [1.00390625, -2.0078125, 0.33325195, -0.125, 3.5, 0.0000612736, -0.75, 5.25, -1.125],
        dtype=np.float32,
    )
    weights_pattern = np.asarray([0x3F80, 0xBF80, 0x4000, 0x0080, 0x4040, 0x0001], dtype=np.uint16)
    for width in widths:
        rows = 3
        weights = np.resize(weights_pattern, rows * width)
        activations = np.resize(activations_pattern, 8 * width).reshape(8, width)
        matrix_storage = (ctypes.c_uint16 * weights.size).from_buffer_copy(weights.tobytes())
        matrix = ctypes.cast(matrix_storage, ctypes.POINTER(ctypes.c_uint16))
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
        output = np.full(8 * rows + 2, np.float32(47), dtype=np.float32)
        if kernel(ctypes.byref(view), pointer(activations), width, pointer(output)) != 0:
            raise AssertionError(f"NASM AVX2 kernel failed at width {width}")
        for token in range(8):
            expected = np.empty(rows, dtype=np.float32)
            if oracle(matrix, pointer(activations[token]), width, rows, pointer(expected)) != 0:
                raise AssertionError("grouped C oracle rejected synthetic input")
            begin = token * rows
            if np.max(np.abs(output[begin : begin + rows] - expected)) > 2e-5:
                raise AssertionError(f"NASM/oracle mismatch at width {width}")
        if not np.array_equal(output[-2:], np.asarray([47, 47], dtype=np.float32)):
            raise AssertionError(f"NASM AVX2 kernel overwrote guards at width {width}")
    return widths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, records = parse(args.capture)
    activations = float_values(records["relative_projection_input"]).reshape(8, 2304)
    upstream = float_values(records["relative_projection_output"]).reshape(8, 384)
    weight_bytes = args.weight_payload.read_bytes()
    matrix_storage = (ctypes.c_uint16 * (2304 * 384)).from_buffer_copy(weight_bytes)
    matrix = ctypes.cast(matrix_storage, ctypes.POINTER(ctypes.c_uint16))
    view = TensorRange(
        30,
        2,
        (ctypes.c_uint64 * 2)(2304, 384),
        len(weight_bytes),
        0,
        384,
        len(weight_bytes),
        matrix,
    )
    library = ctypes.CDLL(str(args.runtime.resolve()))
    signature = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    nasm = library.inkling_bf16_project_batch8_avx2_nasm
    nasm.argtypes, nasm.restype = signature, ctypes.c_int
    sse2 = library.inkling_bf16_project_batch8_sse2
    sse2.argtypes, sse2.restype = signature, ctypes.c_int
    staged_c = library.inkling_bf16_project_batch8_avx2_staged
    staged_c.argtypes, staged_c.restype = signature, ctypes.c_int
    available = library.inkling_bf16_project_batch8_avx2_available
    available.restype = ctypes.c_int
    actual = np.full((8, 384), np.nan, dtype=np.float32)
    expected_sse2 = np.full_like(actual, np.nan)
    expected_c = np.full_like(actual, np.nan)
    result = nasm(ctypes.byref(view), pointer(activations), 2304, pointer(actual))
    if not available():
        if result != 2:
            raise AssertionError("X5675 NASM AVX2 entry did not reject unsupported ISA")
        if sse2(ctypes.byref(view), pointer(activations), 2304, pointer(expected_sse2)) != 0:
            raise AssertionError("SSE2 fallback failed")
        error = float(np.max(np.abs(expected_sse2 - upstream)))
        if error > 2e-4:
            raise AssertionError("X5675 SSE2 fallback exceeded upstream tolerance")
        report = {
            "task": "P1.357",
            "avx2_available": False,
            "nasm_candidate_status": result,
            "sse2_fallback_max_error": error,
            "nasm_candidate_executed": False,
        }
    else:
        if result != 0:
            raise AssertionError(f"NASM AVX2 candidate returned status {result}")
        if sse2(ctypes.byref(view), pointer(activations), 2304, pointer(expected_sse2)) != 0:
            raise AssertionError("SSE2 reference failed")
        if staged_c(ctypes.byref(view), pointer(activations), 2304, pointer(expected_c)) != 0:
            raise AssertionError("C staged reference failed")
        upstream_error = float(np.max(np.abs(actual - upstream)))
        sse2_error = float(np.max(np.abs(actual - expected_sse2)))
        c_error = float(np.max(np.abs(actual - expected_c)))
        if max(upstream_error, sse2_error, c_error) > 2e-4:
            raise AssertionError(
                f"NASM AVX2 error exceeded tolerance: upstream={upstream_error}, "
                f"SSE2={sse2_error}, staged C={c_error}, "
                f"actual={actual[0, :4].tolist()}, "
                f"expected={upstream[0, :4].tolist()}"
            )
        tails = check_tails(nasm, library.bf16_f32_project_range_grouped_oracle)
        report = {
            "task": "P1.357",
            "avx2_available": True,
            "nasm_candidate_executed": True,
            "outputs": int(actual.size),
            "max_abs_error_vs_upstream": upstream_error,
            "max_abs_error_vs_sse2": sse2_error,
            "max_abs_error_vs_staged_c": c_error,
            "synthetic_tail_widths": tails,
            "synthetic_oracle_tolerance": 2e-5,
            "guard_values_preserved": True,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
