#!/usr/bin/env python3
"""Run and summarize the native, CPU-only P1.436 expert FFN benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_manifest() -> dict:
    model = "unknown"
    flags = []
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") and model == "unknown":
                model = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and not flags:
                flags = line.split(":", 1)[1].split()
    except OSError:
        pass
    frequency = None
    try:
        frequency_khz = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        frequency = int(frequency_khz.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        pass
    thermal = []
    for temp_path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            value = int(temp_path.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            continue
        thermal.append({"path": str(temp_path), "millidegrees_c": value})
    return {
        "model": model,
        "logical_cpus_online": os.cpu_count(),
        "allowed_cpus_before_pin": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "flags": flags,
        "memory_total_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "cpu0_frequency_khz_observed": frequency,
        "thermal_zones_observed": thermal,
        "load_average_before_run": os.getloadavg(),
    }


def gpu_snapshot() -> dict:
    query = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,power.limit,power.draw",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(query, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        return {"available": False, "reason": str(error)}
    return {"available": True, "raw": result.stdout.strip().splitlines()}


def tool_version(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.splitlines()[0] if result.stdout else None


def median_mad(values: list[float]) -> dict:
    middle = statistics.median(values)
    return {
        "median": middle,
        "mad": statistics.median(abs(value - middle) for value in values),
        "min": min(values),
        "max": max(values),
    }


def parse_log(path: Path) -> dict:
    output = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("parity_max_abs "):
            output["parity_max_abs"] = {
                key: float(value)
                for item in line.split()[1:]
                for key, value in (item.split("=", 1),)
            }
        elif line.startswith(("peak_rss_kib=", "measured_process_cpu_ns=")):
            output.update(
                {
                    key: int(value)
                    for item in line.split()
                    for key, value in (item.split("=", 1),)
                }
            )
    required = {
        "parity_max_abs",
        "peak_rss_kib",
        "repeats",
        "warmups",
        "worker_threads",
        "measured_process_cpu_ns",
        "measured_wall_ns",
    }
    if not required.issubset(output):
        raise ValueError("native benchmark log lacks required summary fields")
    if max(output["parity_max_abs"].values()) > 1e-3:
        raise ValueError("native benchmark parity gate failed")
    return output


def run(args: argparse.Namespace) -> dict:
    if not args.runner.is_file() or not args.bundle.is_file():
        raise FileNotFoundError("native runner or prepared benchmark bundle is missing")
    cpu_before_pin = cpu_manifest()
    requested_cpus = set(args.cpus)
    allowed_cpus = os.sched_getaffinity(0)
    if not requested_cpus or not requested_cpus.issubset(allowed_cpus):
        raise ValueError("requested CPU set is empty or outside the allowed CPU set")
    os.sched_setaffinity(0, requested_cpus)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    args.raw_csv.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.raw_csv.open("w", encoding="utf-8") as raw,
        args.log.open("w", encoding="utf-8") as log,
    ):
        subprocess.run(
            [
                str(args.runner.resolve()),
                str(args.bundle.resolve()),
                str(args.warmups),
                str(args.repeats),
                args.iq2_isa,
                args.iq4_isa,
                str(args.worker_threads),
            ],
            check=True,
            stdout=raw,
            stderr=log,
            env=env,
        )
    with args.raw_csv.open(encoding="utf-8") as raw_stream:
        records = list(csv.DictReader(raw_stream))
    if len(records) != args.repeats:
        raise ValueError("native benchmark produced the wrong number of samples")
    raw_summary = parse_log(args.log)
    cpu_equivalent_cores = (
        raw_summary["measured_process_cpu_ns"] / raw_summary["measured_wall_ns"]
    )
    metrics = {
        field: median_mad([float(row[field]) for row in records])
        for field in (
            "gate_up_ns",
            "situ_ns",
            "down_ns",
            "weighting_ns",
            "aggregation_ns",
            "total_ns",
        )
    }
    total_seconds = metrics["total_ns"]["median"] / 1e9
    summary = {
        "task": args.task,
        "result": "PASS CPU-only native layer-4 expert FFN benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "tools": {
            "python": platform.python_version(),
            "compiler": tool_version(["cc", "--version"]),
            "nvidia_smi": tool_version(["nvidia-smi", "--version"]),
        },
        "cpu": cpu_before_pin,
        "gpu_before": gpu_snapshot(),
        "execution": {
            "backend": "project-owned C/NASM CPU operators",
            "iq2_xxs_isa": args.iq2_isa,
            "iq4_nl_isa": args.iq4_isa,
            "affinity": sorted(requested_cpus),
            "requested_worker_threads": args.worker_threads,
            "worker_threads": raw_summary["worker_threads"],
            "openmp_openblas_mkl_threads": 1,
            "cuda_visible_devices": "empty",
            "warmups": args.warmups,
            "repetitions": args.repeats,
            "tokens_per_iteration": 8,
            "routes_per_iteration": 64,
            "unique_expert_slices": 33,
        },
        "source": {
            "commit": args.source_commit,
            "dirty_tree_at_measurement": args.dirty_tree,
            "native_binary_sha256": sha256(args.runner),
            "bundle_sha256": sha256(args.bundle),
            "capture_sha256": sha256(args.capture),
            "gate_input_sha256": sha256(args.gate_input),
            "gate_weights_sha256": sha256(args.gate_weights),
            "down_weights_sha256": sha256(args.down_weights),
            "build_flags": args.build_flags,
        },
        "model": {
            "name": "Inkling-2-Mini-GSQ-RCO-IQ3_S",
            "sha256": "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
            "source_revision": "171527522610996f5f0acf12334e185156ca8f44",
            "adapter": None,
            "prompt": "What is 1 + 1?",
            "captured_tokens": 8,
            "generation": False,
        },
        "latency_ns": metrics,
        "throughput": {
            "routes_per_second": 64.0 / total_seconds,
            "graph_positions_per_second": 8.0 / total_seconds,
            "note": "positions processed through one FFN slice, not generated tokens",
        },
        "cpu_utilization_one_core_percent": 100.0 * cpu_equivalent_cores,
        "cpu_equivalent_cores_used": cpu_equivalent_cores,
        "cpu_utilization_percent_of_allowed_capacity": (
            100.0 * cpu_equivalent_cores / len(requested_cpus)
        ),
        "peak_rss_kib": raw_summary["peak_rss_kib"],
        "parity_max_abs": raw_summary["parity_max_abs"],
        "gpu_after": gpu_snapshot(),
        "scope": "one fixed layer-4 expert FFN graph slice; no full-model inference claim",
        "performance_baseline": True,
        "optimization_claim": False,
        "full_model_performance_claim": False,
        "raw_samples_csv": args.raw_csv.name,
        "raw_stderr_log": args.log.name,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "runner",
        "bundle",
        "raw-csv",
        "log",
        "out",
        "capture",
        "gate-input",
        "gate-weights",
        "down-weights",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--build-flags", required=True)
    parser.add_argument("--dirty-tree", choices=("true", "false"), required=True)
    parser.add_argument(
        "--cpus",
        type=lambda value: [int(cpu) for cpu in value.split(",")],
        default=[0],
    )
    parser.add_argument("--task", default="P1.437")
    parser.add_argument("--worker-threads", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument(
        "--iq2-isa", choices=("auto", "scalar", "ssse3"), default="auto"
    )
    parser.add_argument(
        "--iq4-isa", choices=("auto", "scalar", "ssse3"), default="scalar"
    )
    args = parser.parse_args()
    if (
        args.worker_threads < 1
        or len(set(args.cpus)) != len(args.cpus)
        or len(args.cpus) < args.worker_threads
    ):
        parser.error("worker threads must be positive and no greater than the requested CPU set")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
