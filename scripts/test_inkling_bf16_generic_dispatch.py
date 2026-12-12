#!/usr/bin/env python3
"""Validate runtime-dispatched BF16 batches across token counts 1–17."""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
from benchmark_inkling_bf16_projection import cpu_info, sha256
from verify_inkling_bf16_avx2_candidate import TensorRange, float_values, pointer
from verify_inkling_layer0_relative_projection_capture import parse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--task", default="P1.356")
    args = parser.parse_args()
    _, records = parse(args.capture)
    source_activations = float_values(records["relative_projection_input"]).reshape(8, 2304)
    source_outputs = float_values(records["relative_projection_output"]).reshape(8, 384)
    activations = np.tile(source_activations, (3, 1))
    expected = np.tile(source_outputs, (3, 1))
    weight_bytes = args.weight_payload.read_bytes()
    if len(weight_bytes) != 2304 * 384 * 2:
        raise ValueError("pinned matrix has unexpected size")
    storage = (ctypes.c_uint16 * (2304 * 384)).from_buffer_copy(weight_bytes)
    matrix = ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint16))
    descriptor = TensorRange(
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
    batch_signature = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    dispatched = library.inkling_bf16_project_batch
    dispatched.argtypes, dispatched.restype = batch_signature, ctypes.c_int
    explicit = library.inkling_bf16_project_batch_sse2
    explicit.argtypes, explicit.restype = batch_signature, ctypes.c_int
    available = library.inkling_bf16_project_batch8_avx2_available
    available.restype = ctypes.c_int
    staged_available = library.inkling_bf16_project_batch8_avx2_staged_available
    staged_available.restype = ctypes.c_int
    nasm_available = library.inkling_bf16_project_batch8_avx2_nasm_available
    nasm_available.restype = ctypes.c_int
    results = []
    for count in range(1, 18):
        expected_output = np.ascontiguousarray(expected[:count])
        baseline = np.full((count, 384), np.float32(-73), dtype=np.float32)
        actual_guarded = np.full(count * 384 + 2, np.float32(-73), dtype=np.float32)
        if (
            explicit(ctypes.byref(descriptor), pointer(activations), 2304, count, pointer(baseline))
            != 0
        ):
            raise AssertionError(f"explicit SSE2 API failed for {count} tokens")
        if (
            dispatched(
                ctypes.byref(descriptor), pointer(activations), 2304, count, pointer(actual_guarded)
            )
            != 0
        ):
            raise AssertionError(f"runtime API failed for {count} tokens")
        actual = actual_guarded[:-2].reshape(count, 384)
        upstream_error = float(np.max(np.abs(actual - expected_output)))
        baseline_error = float(np.max(np.abs(actual - baseline)))
        if upstream_error > 2e-4 or baseline_error > 2e-4:
            raise AssertionError(f"runtime batch parity failed for {count} tokens")
        if not np.array_equal(actual_guarded[-2:], np.asarray([-73, -73], dtype=np.float32)):
            raise AssertionError(f"runtime API overwrote guards for {count} tokens")
        results.append(
            {
                "tokens": count,
                "outputs": count * 384,
                "max_abs_error_vs_upstream": upstream_error,
                "max_abs_error_vs_explicit_sse2": baseline_error,
                "guards_preserved": True,
            }
        )

    untouched = np.full(2, np.float32(17), dtype=np.float32)
    if dispatched(
        ctypes.byref(descriptor), pointer(activations), 2304, 0, pointer(untouched)
    ) != 1 or not np.all(untouched == 17):
        raise AssertionError("runtime API accepted zero tokens or modified output")
    if dispatched(
        ctypes.byref(descriptor), pointer(activations), 2303, 1, pointer(untouched)
    ) != 1 or not np.all(untouched == 17):
        raise AssertionError("runtime API accepted a mismatched activation width")

    commit_result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    commit = args.source_commit or (
        commit_result.stdout.strip() if commit_result.returncode == 0 else "unknown"
    )
    status_result = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    source_files = [
        "shared/inkling_bf16_runtime.c",
        "shared/inkling_bf16_runtime.h",
        "shared/inkling_bf16_batch8_avx2.c",
        "scripts/test_inkling_bf16_generic_dispatch.py",
    ]
    report = {
        "task": args.task,
        "source_commit": commit,
        "dirty_tree": (
            bool(status_result.stdout.strip()) if status_result.returncode == 0 else None
        ),
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu": cpu_info(),
        },
        "runtime_binary_sha256": sha256(args.runtime),
        "source_sha256": {name: sha256(Path(name)) for name in source_files},
        "fixture": {
            "weight_sha256": sha256(args.weight_payload),
            "capture_sha256": sha256(args.capture),
            "tokens_tested": list(range(1, 18)),
            "output_rows": 384,
        },
        "runtime_avx2_available": bool(available()),
        "staged_candidate_linked_and_runtime_available": bool(staged_available()),
        "nasm_candidate_linked_and_runtime_available": bool(nasm_available()),
        "zero_count_and_mismatched_width_rejected_without_output_write": True,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "task": args.task,
                "runtime_avx2_available": report["runtime_avx2_available"],
                "staged_candidate_available": report[
                    "staged_candidate_linked_and_runtime_available"
                ],
                "nasm_candidate_available": report["nasm_candidate_linked_and_runtime_available"],
                "token_counts_passed": len(results),
                "max_upstream_error": max(row["max_abs_error_vs_upstream"] for row in results),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
