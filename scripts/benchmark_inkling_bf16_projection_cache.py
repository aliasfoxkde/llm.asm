#!/usr/bin/env python3
"""Compare batch and repeated SSE2 projection with warm and evicted weights."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from benchmark_inkling_bf16_projection import cpu_info, sha256, summary
from verify_inkling_layer0_relative_projection_capture import parse as parse_capture

ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
CAPTURE_SHA256 = "421456993055106ce4f9f0053be466152d87119c13911e9c87509fae18600713"
WEIGHT_SHA256 = "045ca8a488127a282aaec4b1d92213a8d3e2b2f9a9699896c39dfb453fc4622e"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--payload-manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--raw-log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--build-flags", default="unknown")
    parser.add_argument("--source-commit")
    parser.add_argument("--dirty-tree", choices=("true", "false"))
    args = parser.parse_args()
    if args.warmups < 1 or args.samples < 3:
        raise ValueError("benchmark requires warmups and at least three samples")
    if sha256(args.capture) != CAPTURE_SHA256:
        raise ValueError("input capture hash differs from P1.341")
    weight = args.weight_payload.read_bytes()
    if sha256(args.weight_payload) != WEIGHT_SHA256 or len(weight) != 1_769_472:
        raise ValueError("BF16 weight payload differs from the pinned model")
    if json.loads(args.payload_manifest.read_text()).get("model_sha256") != MODEL_SHA256:
        raise ValueError("payload manifest model identity differs")
    _, records = parse_capture(args.capture)
    activations = np.fromiter(
        (float.fromhex(value) for value in records["relative_projection_input"]["values_hex"].split(",")),
        dtype=np.float32,
    ).reshape(8, 2304)
    expected = np.fromiter(
        (float.fromhex(value) for value in records["relative_projection_output"]["values_hex"].split(",")),
        dtype=np.float32,
    ).reshape(8, 384)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    activation_path = args.work_dir / "activations.f32"
    expected_path = args.work_dir / "projection-reference.f32"
    activation_path.write_bytes(activations.tobytes())
    expected_path.write_bytes(expected.tobytes())
    completed = subprocess.run(
        [str(args.bench), str(args.weight_payload), str(activation_path), str(expected_path),
         str(args.warmups), str(args.samples)],
        check=True, capture_output=True, text=True,
    )
    args.raw_log.parent.mkdir(parents=True, exist_ok=True)
    args.raw_log.write_text(completed.stdout)
    rows = [line.split("\t") for line in completed.stdout.splitlines()]
    header = ["sample", "warm_single_ns", "warm_single_cpu_ns", "warm_batch_ns",
              "warm_batch_cpu_ns", "cold_single_ns", "cold_single_cpu_ns",
              "cold_batch_ns", "cold_batch_cpu_ns"]
    if not rows or rows[0] != header:
        raise ValueError("benchmark emitted an unknown sample schema")
    samples = [{"sample": int(row[0]),
                "warm_single_ns": int(row[1]), "warm_single_cpu_ns": int(row[2]),
                "warm_batch_ns": int(row[3]), "warm_batch_cpu_ns": int(row[4]),
                "cold_single_ns": int(row[5]), "cold_single_cpu_ns": int(row[6]),
                "cold_batch_ns": int(row[7]), "cold_batch_cpu_ns": int(row[8])}
               for row in rows[1:]]
    if len(samples) != args.samples:
        raise ValueError("benchmark sample count differs")
    commit = args.source_commit or subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    dirty = (args.dirty_tree == "true") if args.dirty_tree is not None else bool(
        subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                       check=True, capture_output=True, text=True).stdout.strip()
    )
    source_paths = (
        ROOT / "scripts/benchmark_inkling_bf16_projection.py",
        ROOT / "scripts/benchmark_inkling_bf16_projection_cache.py",
        ROOT / "scripts/reference/inkling_bf16_projection_cache_bench.c",
        ROOT / "scripts/reference/bf16_matvec_oracle.c",
        ROOT / "shared/inkling_bf16_matmul.asm",
        ROOT / "shared/inkling_bf16_runtime.c",
        ROOT / "shared/inkling_bf16_runtime.h",
    )
    operations = 2 * 2304 * 384 * 8
    summaries = {
        "warm_single_token": summary(samples, "warm_single_ns", operations),
        "warm_variable_batch": summary(samples, "warm_batch_ns", operations),
        "cold_single_token": summary(samples, "cold_single_ns", operations),
        "cold_variable_batch": summary(samples, "cold_batch_ns", operations),
    }
    result = {
        "task": "P1.352",
        "run_id": f"p1-352-{platform.node()}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit, "dirty_tree": dirty,
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        "host": {"node": platform.node(), "system": platform.system(),
                 "release": platform.release(), "machine": platform.machine(), "cpu": cpu_info()},
        "runtime_binary_sha256": sha256(args.runtime), "benchmark_binary_sha256": sha256(args.bench),
        "build_flags": args.build_flags,
        "fixture": {"model_sha256": MODEL_SHA256, "weight_payload_sha256": WEIGHT_SHA256,
                    "capture_sha256": CAPTURE_SHA256, "tokens": 8, "input_width": 2304,
                    "output_rows": 384, "matrix_bytes": len(weight),
                    "matrix_residency_policy": "warm mode pre-runs selected backend; cold mode CLFLUSHes all matrix cache lines before timer"},
        "execution": {"threads": 1, "gpu_compute_used": False,
                      "warmups_per_backend_cache_mode": args.warmups,
                      "paired_samples": args.samples,
                      "pairing": "four variants rotated in order across samples",
                      "quality_check": "both paths exact grouped-C parity and upstream tolerance",
                      "timing_clock": "CLOCK_MONOTONIC_RAW",
                      "cold_flush": "CPUID-reported CLFLUSH line size; CLFLUSH each matrix line; MFENCE; flush excluded from timed interval"},
        "raw_log_sha256": sha256(args.raw_log), "samples": samples,
        "summaries": summaries,
        "batch_speedup_warm": summaries["warm_single_token"]["median_ns"] /
                              summaries["warm_variable_batch"]["median_ns"],
        "batch_speedup_cold": summaries["cold_single_token"]["median_ns"] /
                              summaries["cold_variable_batch"]["median_ns"],
        "end_to_end_model_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS P1.352 {platform.node()}: warm {result['batch_speedup_warm']:.3f}x, "
          f"cold {result['batch_speedup_cold']:.3f}x batch speedup")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
