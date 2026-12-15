#!/usr/bin/env python3
"""Run and summarize the fixed layer-zero BF16 assembly/C microbenchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_inkling_layer0_relative_projection_capture import parse as parse_capture  # noqa: E402

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
CAPTURE_SHA256 = "421456993055106ce4f9f0053be466152d87119c13911e9c87509fae18600713"
WEIGHT_SHA256 = "045ca8a488127a282aaec4b1d92213a8d3e2b2f9a9699896c39dfb453fc4622e"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cpu_info() -> dict:
    info: dict[str, str] = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in {
            "model name",
            "cpu family",
            "model",
            "stepping",
            "microcode",
            "flags",
            "cpu MHz",
            "cpu cores",
            "siblings",
        }:
            info.setdefault(key.strip(), value.strip())
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    cpu_id = affinity[0] if affinity else 0
    frequency_path = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq")

    def read_optional(name: str) -> str | None:
        path = frequency_path / name
        return path.read_text().strip() if path.exists() else None

    topology = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/topology")

    def read_topology(name: str) -> str | None:
        path = topology / name
        return path.read_text().strip() if path.exists() else None

    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, sep, value = line.partition(":")
        if sep and key in {"MemTotal", "MemAvailable"}:
            memory[key] = value.strip()
    cgroup = {}
    for name in ("cpu.max", "memory.max"):
        path = Path("/sys/fs/cgroup") / name
        if path.exists():
            cgroup[name] = path.read_text().strip()
    nodes = sorted(path.name for path in Path("/sys/devices/system/node").glob("node[0-9]*"))
    cache_hierarchy = []
    for cache in sorted(Path(f"/sys/devices/system/cpu/cpu{cpu_id}/cache").glob("index*")):
        try:
            cache_hierarchy.append(
                {
                    "index": cache.name,
                    "level": (cache / "level").read_text().strip(),
                    "type": (cache / "type").read_text().strip(),
                    "size": (cache / "size").read_text().strip(),
                    "shared_cpu_list": (cache / "shared_cpu_list").read_text().strip(),
                }
            )
        except OSError:
            continue
    temperatures = []
    for path in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            zone_type = (path / "type").read_text().strip()
            raw = int((path / "temp").read_text().strip())
            if "cpu" in zone_type.lower() or "x86" in zone_type.lower():
                temperatures.append({"type": zone_type, "celsius": raw / 1000.0})
        except (OSError, ValueError):
            continue
    return {
        "model": info.get("model name", platform.processor()),
        "family": info.get("cpu family"),
        "model_number": info.get("model"),
        "stepping": info.get("stepping"),
        "microcode": info.get("microcode"),
        "flags": info.get("flags", "").split(),
        "allowed_cpus": affinity,
        "process_affinity": affinity,
        "logical_cpus_online": os.cpu_count(),
        "cpu_cores_reported": info.get("cpu cores"),
        "siblings_reported": info.get("siblings"),
        "thread_count": 1,
        "core_id": read_topology("core_id"),
        "package_id": read_topology("physical_package_id"),
        "thread_siblings": read_topology("thread_siblings_list"),
        "numa_nodes": nodes,
        "memory": memory,
        "cgroup_limits": cgroup,
        "cache_hierarchy": cache_hierarchy,
        "thermal_zones": temperatures,
        "sampled_mhz": info.get("cpu MHz"),
        "governor": read_optional("scaling_governor"),
        "min_frequency_khz": read_optional("scaling_min_freq"),
        "max_frequency_khz": read_optional("scaling_max_freq"),
    }


def summary(samples: list[dict[str, int | str]], key: str, operations: int) -> dict:
    values = [int(sample[key]) for sample in samples]
    median = statistics.median(values)
    return {
        "median_ns": median,
        "p10_ns": float(np.percentile(values, 10)),
        "p90_ns": float(np.percentile(values, 90)),
        "min_ns": min(values),
        "max_ns": max(values),
        "projection_sets_per_second": 1e9 / median,
        "projected_tokens_per_second": 8e9 / median,
        "nominal_gflop_per_second": operations / median,
        "median_process_cpu_utilization_percent": 100.0
        * statistics.median([int(sample[key.replace("_ns", "_cpu_ns")]) for sample in samples])
        / median,
    }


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
        raise ValueError("benchmark requires at least one warmup and three samples")
    if sha256(args.capture) != CAPTURE_SHA256:
        raise ValueError("input capture hash differs from the P1.341 fixture")
    weight = args.weight_payload.read_bytes()
    if sha256(args.weight_payload) != WEIGHT_SHA256 or len(weight) != 1_769_472:
        raise ValueError("BF16 weight differs from the pinned payload")
    manifest = json.loads(args.payload_manifest.read_text())
    if manifest.get("model_sha256") != MODEL_SHA256:
        raise ValueError("payload manifest model identity differs")
    _, records = parse_capture(args.capture)
    activations = np.fromiter(
        (
            float.fromhex(value)
            for value in records["relative_projection_input"]["values_hex"].split(",")
        ),
        dtype=np.float32,
    ).reshape(8, 2304)
    expected = np.fromiter(
        (
            float.fromhex(value)
            for value in records["relative_projection_output"]["values_hex"].split(",")
        ),
        dtype=np.float32,
    ).reshape(8, 384)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    activation_path = args.work_dir / "activations.f32"
    expected_path = args.work_dir / "projection-reference.f32"
    activation_path.write_bytes(activations.tobytes())
    expected_path.write_bytes(expected.tobytes())
    command = [
        str(args.bench),
        str(args.weight_payload),
        str(activation_path),
        str(expected_path),
        str(args.warmups),
        str(args.samples),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    args.raw_log.parent.mkdir(parents=True, exist_ok=True)
    args.raw_log.write_text(completed.stdout)
    rows = [line.split("\t") for line in completed.stdout.splitlines()]
    if not rows or rows[0] != [
        "sample",
        "order",
        "assembly_ns",
        "assembly_cpu_ns",
        "c_oracle_ns",
        "c_oracle_cpu_ns",
    ]:
        raise ValueError("benchmark emitted an unknown raw sample schema")
    samples = [
        {
            "sample": int(row[0]),
            "order": row[1],
            "assembly_ns": int(row[2]),
            "assembly_cpu_ns": int(row[3]),
            "c_oracle_ns": int(row[4]),
            "c_oracle_cpu_ns": int(row[5]),
        }
        for row in rows[1:]
    ]
    if len(samples) != args.samples:
        raise ValueError("benchmark sample count differs")
    operations = 2 * 2304 * 384 * 8
    asm_summary = summary(samples, "assembly_ns", operations)  # type: ignore[arg-type]
    c_summary = summary(samples, "c_oracle_ns", operations)  # type: ignore[arg-type]
    git_commit = (
        args.source_commit
        or subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    dirty = (
        (args.dirty_tree == "true")
        if args.dirty_tree is not None
        else bool(
            subprocess.run(
                ["git", "-C", str(ROOT), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    )
    source_paths = (
        ROOT / "scripts/benchmark_inkling_bf16_projection.py",
        ROOT / "scripts/reference/inkling_bf16_projection_bench.c",
        ROOT / "scripts/reference/bf16_matvec_oracle.c",
        ROOT / "shared/inkling_bf16_matmul.asm",
        ROOT / "shared/inkling_bf16_runtime.c",
        ROOT / "shared/inkling_bf16_runtime.h",
    )
    result = {
        "task": "P1.344",
        "run_id": f"p1-344-{platform.node()}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_commit,
        "dirty_tree": dirty,
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu": cpu_info(),
        },
        "runtime_binary_sha256": sha256(args.runtime),
        "benchmark_binary_sha256": sha256(args.bench),
        "build_flags": args.build_flags,
        "fixture": {
            "model_sha256": MODEL_SHA256,
            "weight_payload_sha256": WEIGHT_SHA256,
            "capture_sha256": CAPTURE_SHA256,
            "prompt": "What is 1 + 1?",
            "tokens": 8,
            "input_width": 2304,
            "output_rows": 384,
            "matrix_bytes": len(weight),
            "matrix_residency_policy": "warm cache; no cache flush",
        },
        "execution": {
            "threads": 1,
            "gpu_compute_used": False,
            "warmups_per_backend": args.warmups,
            "measured_paired_samples": args.samples,
            "pairing": "interleaved AB/BA order within one process; C/assembly order alternates",
            "quality_check": "C oracle equals assembly exactly and both match all captured outputs within 2e-4 before timing",
            "timing_clock": "CLOCK_MONOTONIC_RAW",
            "measured_work": "eight 384x2304 matvecs",
        },
        "raw_log_sha256": sha256(args.raw_log),
        "samples": samples,
        "assembly": asm_summary,
        "c_oracle": c_summary,
        "assembly_over_c_speedup": c_summary["median_ns"] / asm_summary["median_ns"],
        "end_to_end_model_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS P1.344 {platform.node()}: assembly median {asm_summary['median_ns']:.0f} ns, "
        f"C oracle median {c_summary['median_ns']:.0f} ns, "
        f"operator ratio {result['assembly_over_c_speedup']:.3f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
