#!/usr/bin/env python3
"""Run warmed, interleaved scalar-versus-SSSE3 IQ4_NL down-stage measurements."""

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
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(values: list[float]) -> dict[str, float]:
    median = statistics.median(values)
    return {
        "median": median,
        "mad": statistics.median(abs(value - median) for value in values),
        "min": min(values),
        "max": max(values),
    }


def cpu_manifest() -> dict:
    model = "unknown"
    flags: list[str] = []
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name") and model == "unknown":
            model = line.split(":", 1)[1].strip()
        elif line.startswith("flags") and not flags:
            flags = line.split(":", 1)[1].split()
    frequency = None
    try:
        frequency = int(
            Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
            .read_text(encoding="ascii")
            .strip()
        )
    except (OSError, ValueError):
        pass
    thermal = []
    for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            thermal.append(
                {
                    "path": str(path),
                    "millidegrees_c": int(path.read_text(encoding="ascii").strip()),
                }
            )
        except (OSError, ValueError):
            continue
    return {
        "model": model,
        "logical_cpus_online": os.cpu_count(),
        "flags": flags,
        "cpu0_frequency_khz_before": frequency,
        "load_average_before": os.getloadavg(),
        "memory_total_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "allowed_cpus_before_pin": sorted(os.sched_getaffinity(0)),
        "thermal_zones": thermal,
    }


def run_one(runner: Path, bundle: Path, iq4_isa: str, warmups: int, cpu: int) -> dict:
    result = subprocess.run(
        [str(runner), str(bundle), str(warmups), "1", "ssse3", iq4_isa],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
    )
    row = next(csv.DictReader(result.stdout.splitlines()))
    parity_line = next(
        line
        for line in result.stderr.splitlines()
        if line.startswith("parity_max_abs ")
    )
    parity = {
        key: float(value)
        for key, value in (field.split("=", 1) for field in parity_line.split()[1:])
    }
    if max(parity.values()) > 1e-3:
        raise RuntimeError(f"IQ4_NL {iq4_isa} failed full-chain parity: {parity}")
    if int(row["cpu"]) != cpu:
        raise RuntimeError(f"benchmark migrated from CPU {cpu} to {row['cpu']}")
    cpu_line = next(
        line
        for line in result.stderr.splitlines()
        if line.startswith("measured_process_cpu_ns=")
    )
    cpu_stats = {
        key: int(value)
        for key, value in (field.split("=", 1) for field in cpu_line.split())
    }
    return {
        key: float(row[key])
        for key in (
            "gate_up_ns",
            "situ_ns",
            "down_ns",
            "weighting_ns",
            "aggregation_ns",
            "total_ns",
        )
    } | {
        "parity_max_abs": parity,
        "measured_process_cpu_ns": cpu_stats["measured_process_cpu_ns"],
        "measured_wall_ns": cpu_stats["measured_wall_ns"],
        "cpu_utilization_one_core_percent": 100.0
        * cpu_stats["measured_process_cpu_ns"]
        / cpu_stats["measured_wall_ns"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--dirty-tree", choices=("true", "false"), required=True)
    args = parser.parse_args()
    if args.pairs < 7 or args.warmups < 1:
        parser.error("P1.439 requires at least seven pairs and one warm-up per run")
    if not args.runner.is_file() or not args.bundle.is_file():
        parser.error("runner and benchmark bundle must exist")
    if args.cpu not in os.sched_getaffinity(0):
        parser.error(f"CPU {args.cpu} is outside the allowed CPU set")
    os.sched_setaffinity(0, {args.cpu})
    samples = {"scalar": [], "ssse3": []}
    started = datetime.now(timezone.utc).isoformat()
    for pair in range(args.pairs):
        order = ("scalar", "ssse3") if pair % 2 == 0 else ("ssse3", "scalar")
        for isa in order:
            sample = run_one(
                args.runner.resolve(),
                args.bundle.resolve(),
                isa,
                args.warmups,
                args.cpu,
            )
            sample["pair"] = pair
            samples[isa].append(sample)
    metrics = {
        isa: {
            stage: summarize([sample[stage] for sample in runs])
            for stage in ("down_ns", "total_ns")
        }
        for isa, runs in samples.items()
    }
    down_gain = (
        1.0
        - metrics["ssse3"]["down_ns"]["median"] / metrics["scalar"]["down_ns"]["median"]
    )
    chain_change = (
        metrics["ssse3"]["total_ns"]["median"] / metrics["scalar"]["total_ns"]["median"]
        - 1.0
    )
    accepted = down_gain >= 0.20 and chain_change <= 0.01
    report = {
        "task": "P1.439",
        "result": "PASS measurements and parity"
        if all(
            max(sample["parity_max_abs"].values()) <= 1e-3
            for runs in samples.values()
            for sample in runs
        )
        else "FAIL parity",
        "timestamp_utc": started,
        "host": platform.node(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "cpu": cpu_manifest(),
        "cpu_affinity": [args.cpu],
        "threads": 1,
        "cuda_visible_devices": "empty",
        "gpu_workload": "none; P1.437 baseline state records V100 utilization",
        "warmups_per_sample": args.warmups,
        "interleaved_pairs": args.pairs,
        "samples": samples,
        "metrics": metrics,
        "cpu_utilization_one_core_percent": {
            isa: summarize(
                [sample["cpu_utilization_one_core_percent"] for sample in runs]
            )
            for isa, runs in samples.items()
        },
        "iq2_xxs_isa": "ssse3",
        "iq4_nl_median_improvement_fraction": down_gain,
        "full_chain_median_regression_fraction": chain_change,
        "acceptance_thresholds": {
            "iq4_nl_down_improvement_minimum": 0.20,
            "full_chain_regression_maximum": 0.01,
        },
        "optimization_accepted_on_host": accepted,
        "runner_sha256": sha256(args.runner),
        "bundle_sha256": sha256(args.bundle),
        "iq2_runtime_library_sha256": sha256(
            args.runner.parent / "libinkling_iq2_xxs_q8_k.so"
        ),
        "iq4_runtime_library_sha256": sha256(
            args.runner.parent / "libinkling_iq4_nl_dispatch.so"
        ),
        "source_commit": args.source_commit,
        "dirty_tree": args.dirty_tree,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.raw.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.raw.write_text(
        json.dumps(samples, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "result",
                    "metrics",
                    "iq4_nl_median_improvement_fraction",
                    "full_chain_median_regression_fraction",
                    "optimization_accepted_on_host",
                )
            },
            indent=2,
        )
    )
    return 0 if report["result"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
