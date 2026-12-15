#!/usr/bin/env python3
"""Paired operator benchmark for the experimental AVX2 and SSE2 batch8 paths."""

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
from typing import cast

import numpy as np
from benchmark_inkling_bf16_projection import cpu_info, sha256, summary
from verify_inkling_bf16_avx2_candidate import TensorRange, float_values, pointer
from verify_inkling_layer0_relative_projection_capture import parse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--task", default="P1.354")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    args = parser.parse_args()
    if args.warmups < 1 or args.samples < 3:
        raise ValueError("benchmark requires warmups and at least three paired samples")

    _, records = parse(args.capture)
    activations = float_values(records["relative_projection_input"]).reshape(8, 2304)
    weight_bytes = args.weight_payload.read_bytes()
    matrix_storage = (ctypes.c_uint16 * (2304 * 384)).from_buffer_copy(weight_bytes)
    matrix = ctypes.cast(matrix_storage, ctypes.POINTER(ctypes.c_uint16))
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
    outputs = np.empty((8, 384), dtype=np.float32)

    library = ctypes.CDLL(str(args.runtime.resolve()))
    signature = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    candidate = library.inkling_bf16_project_batch8_avx2
    candidate.argtypes, candidate.restype = signature, ctypes.c_int
    sse2 = library.inkling_bf16_project_batch8_sse2
    sse2.argtypes, sse2.restype = signature, ctypes.c_int
    staged = library.inkling_bf16_project_batch8_avx2_staged
    staged.argtypes, staged.restype = signature, ctypes.c_int
    nasm = library.inkling_bf16_project_batch8_avx2_nasm
    nasm.argtypes, nasm.restype = signature, ctypes.c_int
    if not library.inkling_bf16_project_batch8_avx2_available():
        raise RuntimeError("AVX2 benchmark requested on an unsupported host")

    def measure(api) -> tuple[int, int]:
        cpu_start = time.process_time_ns()
        start = time.perf_counter_ns()
        if api(ctypes.byref(descriptor), pointer(activations), 2304, pointer(outputs)) != 0:
            raise RuntimeError("projection candidate failed during benchmark")
        elapsed = time.perf_counter_ns() - start
        return elapsed, time.process_time_ns() - cpu_start

    backends = {"sse2": sse2, "avx2_gather": candidate, "avx2_staged": staged, "avx2_nasm": nasm}
    for _ in range(args.warmups):
        for api in backends.values():
            measure(api)
    rows: list[dict[str, object]] = []
    for sample in range(args.samples):
        orders = (
            ("sse2", "avx2_gather", "avx2_staged", "avx2_nasm"),
            ("avx2_gather", "avx2_staged", "avx2_nasm", "sse2"),
            ("avx2_staged", "avx2_nasm", "sse2", "avx2_gather"),
            ("avx2_nasm", "sse2", "avx2_gather", "avx2_staged"),
        )
        order = orders[sample % len(orders)]
        pair: dict[str, object] = {"sample": sample, "order": "-".join(order)}
        for name in order:
            wall, cpu = measure(backends[name])
            pair[f"{name}_ns"], pair[f"{name}_cpu_ns"] = wall, cpu
        rows.append(pair)

    args.raw.parent.mkdir(parents=True, exist_ok=True)
    args.raw.write_text(
        "sample\torder\tsse2_ns\tsse2_cpu_ns\tavx2_gather_ns\tavx2_gather_cpu_ns\t"
        "avx2_staged_ns\tavx2_staged_cpu_ns\tavx2_nasm_ns\tavx2_nasm_cpu_ns\n"
        + "".join(
            f"{r['sample']}\t{r['order']}\t{r['sse2_ns']}\t{r['sse2_cpu_ns']}\t"
            f"{r['avx2_gather_ns']}\t{r['avx2_gather_cpu_ns']}\t"
            f"{r['avx2_staged_ns']}\t{r['avx2_staged_cpu_ns']}\t"
            f"{r['avx2_nasm_ns']}\t{r['avx2_nasm_cpu_ns']}\n"
            for r in rows
        )
    )
    sse2_median = statistics.median(cast("list[float]", [r["sse2_ns"] for r in rows]))
    avx2_median = statistics.median(cast("list[float]", [r["avx2_gather_ns"] for r in rows]))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    report = {
        "task": args.task,
        "run_id": f"{args.task.lower()}-{platform.node()}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "dirty_tree": bool(
            subprocess.run(
                ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
            ).stdout.strip()
        ),
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu": cpu_info(),
        },
        "source_sha256": {
            path: sha256(Path(path))
            for path in (
                "shared/inkling_bf16_runtime.c",
                "shared/inkling_bf16_runtime.h",
                "shared/inkling_bf16_batch8_avx2.c",
                "shared/inkling_bf16_batch8_avx2_nasm.c",
                "shared/inkling_bf16_batch8_avx2_nasm.asm",
                "scripts/benchmark_inkling_bf16_avx2_candidate.py",
                "scripts/verify_inkling_bf16_avx2_candidate.py",
            )
        },
        "runtime_binary_sha256": sha256(args.runtime),
        "fixture": {
            "weight_sha256": sha256(args.weight_payload),
            "capture_sha256": sha256(args.capture),
            "input_width": 2304,
            "rows": 384,
            "tokens": 8,
            "weight_bytes": len(weight_bytes),
        },
        "execution": {
            "threads": 1,
            "warmups_per_backend": args.warmups,
            "paired_samples": args.samples,
            "pairing": "alternating order",
            "scope": "CPU operator only; warm resident matrix",
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
        },
        "sse2": summary(rows, "sse2_ns", 2 * 2304 * 384 * 8),
        "avx2_gather_candidate": summary(rows, "avx2_gather_ns", 2 * 2304 * 384 * 8),
        "avx2_staged_candidate": summary(rows, "avx2_staged_ns", 2 * 2304 * 384 * 8),
        "avx2_nasm_candidate": summary(rows, "avx2_nasm_ns", 2 * 2304 * 384 * 8),
        "gather_speedup_vs_sse2": sse2_median / avx2_median,
        "staged_speedup_vs_sse2": sse2_median
        / statistics.median(cast("list[float]", [r["avx2_staged_ns"] for r in rows])),
        "nasm_speedup_vs_sse2": sse2_median
        / statistics.median(cast("list[float]", [r["avx2_nasm_ns"] for r in rows])),
        "raw_log_sha256": sha256(args.raw),
        "samples": rows,
        "end_to_end_model_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "task": args.task,
                "sse2_median_ns": sse2_median,
                "avx2_gather_median_ns": avx2_median,
                "avx2_staged_median_ns": statistics.median(r["avx2_staged_ns"] for r in rows),  # type: ignore[type-var]
                "avx2_nasm_median_ns": statistics.median(r["avx2_nasm_ns"] for r in rows),  # type: ignore[type-var]
                "staged_speedup_vs_sse2": report["staged_speedup_vs_sse2"],
                "nasm_speedup_vs_sse2": report["nasm_speedup_vs_sse2"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
