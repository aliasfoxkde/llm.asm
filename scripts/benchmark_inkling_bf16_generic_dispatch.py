#!/usr/bin/env python3
"""Compare runtime dispatch with explicit SSE2 for token counts 1-17."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from benchmark_inkling_bf16_projection import cpu_info, sha256
from verify_inkling_bf16_avx2_candidate import TensorRange, float_values, pointer
from verify_inkling_layer0_relative_projection_capture import parse


def summarize(samples: list[dict[str, int]], key: str) -> dict[str, float | int]:
    values = [sample[key] for sample in samples]
    ordered = sorted(values)
    return {
        "median_ns": statistics.median(values),
        "p10_ns": ordered[int(0.10 * (len(ordered) - 1))],
        "p90_ns": ordered[int(0.90 * (len(ordered) - 1))],
        "min_ns": min(values),
        "max_ns": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--source-commit")
    parser.add_argument("--task", default="P1.356")
    args = parser.parse_args()
    if args.warmups < 1 or args.samples < 3:
        raise ValueError("benchmark requires warmups and at least three samples")
    _, records = parse(args.capture)
    initial = float_values(records["relative_projection_input"]).reshape(8, 2304)
    activations = np.tile(initial, (3, 1))
    weights = args.weight_payload.read_bytes()
    storage = (ctypes.c_uint16 * (2304 * 384)).from_buffer_copy(weights)
    matrix = ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint16))
    view = TensorRange(
        30, 2, (ctypes.c_uint64 * 2)(2304, 384), len(weights), 0, 384, len(weights), matrix
    )
    outputs = np.empty((17, 384), dtype=np.float32)
    library = ctypes.CDLL(str(args.runtime.resolve()))
    signature = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    generic = library.inkling_bf16_project_batch
    generic.argtypes, generic.restype = signature, ctypes.c_int
    sse2 = library.inkling_bf16_project_batch_sse2
    sse2.argtypes, sse2.restype = signature, ctypes.c_int
    cpu_avx2 = library.inkling_bf16_project_batch8_avx2_available
    cpu_avx2.restype = ctypes.c_int
    staged_available = library.inkling_bf16_project_batch8_avx2_staged_available
    staged_available.restype = ctypes.c_int
    nasm_available = library.inkling_bf16_project_batch8_avx2_nasm_available
    nasm_available.restype = ctypes.c_int

    def measure(api, count: int) -> tuple[int, int]:
        cpu_start = time.process_time_ns()
        start = time.perf_counter_ns()
        if api(ctypes.byref(view), pointer(activations), 2304, count, pointer(outputs)) != 0:
            raise RuntimeError(f"projection call failed for count {count}")
        return time.perf_counter_ns() - start, time.process_time_ns() - cpu_start

    all_results = []
    raw_lines = ["tokens\tsample\torder\tsse2_ns\tsse2_cpu_ns\tdispatch_ns\tdispatch_cpu_ns"]
    for count in range(1, 18):
        for _ in range(args.warmups):
            measure(sse2, count)
            measure(generic, count)
        samples = []
        for sample in range(args.samples):
            order = ("sse2", "dispatch") if sample % 2 == 0 else ("dispatch", "sse2")
            record: dict[str, int] = {"sample": sample}
            for name in order:
                wall, cpu = measure(generic if name == "dispatch" else sse2, count)
                record[f"{name}_ns"], record[f"{name}_cpu_ns"] = wall, cpu
            samples.append(record)
            raw_lines.append(
                f"{count}\t{sample}\t{'-'.join(order)}\t{record['sse2_ns']}\t"
                f"{record['sse2_cpu_ns']}\t{record['dispatch_ns']}\t{record['dispatch_cpu_ns']}"
            )
        sse2_stats = summarize(samples, "sse2_ns")
        dispatch_stats = summarize(samples, "dispatch_ns")
        all_results.append(
            {
                "tokens": count,
                "sse2": sse2_stats,
                "runtime_dispatch": dispatch_stats,
                "dispatch_speedup": sse2_stats["median_ns"] / dispatch_stats["median_ns"],
            }
        )

    args.raw.parent.mkdir(parents=True, exist_ok=True)
    args.raw.write_text("\n".join(raw_lines) + "\n")
    commit_result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    commit = args.source_commit or (
        commit_result.stdout.strip() if commit_result.returncode == 0 else "unknown"
    )
    status_result = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    sources = [
        "shared/inkling_bf16_runtime.c",
        "shared/inkling_bf16_runtime.h",
        "shared/inkling_bf16_batch8_avx2.c",
        "shared/inkling_bf16_batch8_avx2_nasm.c",
        "shared/inkling_bf16_batch8_avx2_nasm.asm",
        "scripts/benchmark_inkling_bf16_generic_dispatch.py",
    ]
    report = {
        "task": args.task,
        "run_id": f"{args.task.lower()}-{platform.node()}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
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
        "source_sha256": {name: sha256(Path(name)) for name in sources},
        "fixture": {
            "weight_sha256": sha256(args.weight_payload),
            "capture_sha256": sha256(args.capture),
            "input_width": 2304,
            "output_rows": 384,
            "token_counts": list(range(1, 18)),
        },
        "execution": {
            "threads": 1,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "warmups_per_backend": args.warmups,
            "paired_samples_per_count": args.samples,
            "pairing": "alternating backend order",
            "scope": "CPU operator only",
        },
        "runtime_avx2_available": bool(cpu_avx2()),
        "staged_candidate_linked_and_runtime_available": bool(staged_available()),
        "nasm_candidate_linked_and_runtime_available": bool(nasm_available()),
        "raw_sha256": sha256(args.raw),
        "results": all_results,
        "end_to_end_model_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "task": args.task,
                "staged_candidate_available": report[
                    "staged_candidate_linked_and_runtime_available"
                ],
                "nasm_candidate_available": report["nasm_candidate_linked_and_runtime_available"],
                "token_counts": 17,
                "min_dispatch_speedup": min(row["dispatch_speedup"] for row in all_results),  # type: ignore[type-var]
                "count8_speedup": all_results[7]["dispatch_speedup"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
