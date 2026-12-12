#!/usr/bin/env python3
"""Interleave worker-count measurements for the fixed Inkling layer-4 CPU slice."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def parse_native(stdout: str, stderr: str) -> dict:
    rows = list(csv.DictReader(stdout.splitlines()))
    if len(rows) != 1:
        raise ValueError("native runner must return exactly one measured sample")
    summary: dict[str, object] = {}
    for line in stderr.splitlines():
        if line.startswith("worker_mode="):
            summary["worker_mode"] = line.split("=", 1)[1]
        if line.startswith("selected_isa "):
            summary["selected_isa"] = {
                key: value for item in line.split()[1:] for key, value in (item.split("=", 1),)
            }
        elif line.startswith("parity_max_abs "):
            summary["parity_max_abs"] = {
                key: float(value)
                for item in line.split()[1:]
                for key, value in (item.split("=", 1),)
            }
        elif line.startswith(("peak_rss_kib=", "measured_process_cpu_ns=")):
            summary.update(
                {key: int(value) for item in line.split() for key, value in (item.split("=", 1),)}
            )
    if (
        "parity_max_abs" not in summary
        or "selected_isa" not in summary
        or summary.get("worker_threads") is None
    ):
        raise ValueError("native runner summary is incomplete")
    if summary.get("worker_mode", "spawn") not in {"spawn", "pool"}:
        raise ValueError("native runner reported an unknown worker mode")
    if max(summary["parity_max_abs"].values()) > 1e-3:
        raise ValueError("native runner failed the captured-output parity gate")
    return {
        "stages_ns": {key: float(value) for key, value in rows[0].items() if key.endswith("_ns")},
        **summary,
    }


def cpu_state() -> dict:
    try:
        import platform

        return {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "load_average": os.getloadavg(),
            "allowed_cpus": sorted(os.sched_getaffinity(0)),
        }
    except (AttributeError, OSError):
        return {"hostname": os.uname().nodename, "logical_cpus": os.cpu_count()}


def gpu_state() -> dict:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.used,utilization.gpu,power.draw,power.limit,temperature.gpu",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        return {"available": False, "reason": str(error)}
    return {"available": True, "raw": result.stdout.strip().splitlines()}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def execute(
    runner: Path,
    bundle: Path,
    cpus: list[int],
    workers: int,
    warmups: int,
    mode: str = "spawn",
) -> dict:
    started = time.monotonic_ns()
    process = subprocess.run(
        [
            str(runner),
            str(bundle),
            str(warmups),
            "1",
            "auto",
            "auto",
            str(workers),
            mode,
        ],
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
        preexec_fn=lambda: os.sched_setaffinity(0, set(cpus)),
    )
    wall_ns = time.monotonic_ns() - started
    parsed = parse_native(process.stdout, process.stderr)
    parsed["process_wall_ns_including_startup"] = wall_ns
    parsed["native_stdout"] = process.stdout
    parsed["native_stderr"] = process.stderr
    parsed["cpu_equivalent_cores"] = parsed["measured_process_cpu_ns"] / parsed["measured_wall_ns"]
    return parsed


def summarize(samples: list[dict]) -> dict:
    stages = sorted(samples[0]["stages_ns"])
    output = {}
    for stage in stages:
        values = [sample["stages_ns"][stage] for sample in samples]
        median = statistics.median(values)
        output[stage] = {
            "median_ns": median,
            "mad_ns": statistics.median(abs(value - median) for value in values),
            "min_ns": min(values),
            "max_ns": max(values),
        }
    total = output["total_ns"]["median_ns"]
    return {
        "pairs": len(samples),
        "selected_isa": samples[0]["selected_isa"],
        "stages": output,
        "positions_per_second": 8e9 / total,
        "routes_per_second": 64e9 / total,
        "median_cpu_equivalent_cores": statistics.median(
            sample["cpu_equivalent_cores"] for sample in samples
        ),
        "median_peak_rss_kib": statistics.median(sample["peak_rss_kib"] for sample in samples),
        "parity_max_abs": {
            name: max(sample["parity_max_abs"][name] for sample in samples)
            for name in samples[0]["parity_max_abs"]
        },
    }


def parse_cpu_list(value: str) -> list[int]:
    cpus = []
    for item in value.split(","):
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start > end:
                raise ValueError("CPU range start must not exceed its end")
            cpus.extend(range(start, end + 1))
        else:
            cpus.append(int(item))
    return cpus


def summarize_pairs(samples: list[dict]) -> dict:
    ratios = [sample["speedup"] for sample in samples]
    middle = statistics.median(ratios)
    process_ratios = [
        sample["baseline_process_wall_ns"] / sample["candidate_process_wall_ns"]
        for sample in samples
    ]
    return {
        "pairs": len(samples),
        "selected_isa": samples[0]["selected_isa"],
        "median_speedup": middle,
        "speedup_mad": statistics.median(abs(value - middle) for value in ratios),
        "median_process_wall_speedup": statistics.median(process_ratios),
        "median_baseline_total_ns": statistics.median(
            sample["baseline_total_ns"] for sample in samples
        ),
        "median_candidate_total_ns": statistics.median(
            sample["candidate_total_ns"] for sample in samples
        ),
        "median_baseline_process_wall_ns": statistics.median(
            sample["baseline_process_wall_ns"] for sample in samples
        ),
        "median_candidate_process_wall_ns": statistics.median(
            sample["candidate_process_wall_ns"] for sample in samples
        ),
        "pair_results": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--cpus", default="0-11")
    parser.add_argument("--workers", default="1,2,3,4,6,12")
    parser.add_argument("--modes", default="spawn")
    parser.add_argument("--task", default="P1.440")
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        cpus = parse_cpu_list(args.cpus)
        workers = [int(count) for count in args.workers.split(",")]
    except ValueError as error:
        parser.error(str(error))
    allowed = os.sched_getaffinity(0)
    if not cpus or not set(cpus).issubset(allowed):
        parser.error("requested CPU affinity is unavailable")
    if args.pairs < 1 or args.warmups < 0:
        parser.error("pairs must be positive and warmups cannot be negative")
    if len(set(cpus)) != len(cpus) or len(set(workers)) != len(workers):
        parser.error("CPU and worker lists cannot contain duplicates")
    if 1 not in workers or len(workers) < 2:
        parser.error("worker counts must include the one-worker baseline and a candidate")
    if any(count < 1 or count > len(cpus) for count in workers):
        parser.error("each worker count must fit within the selected CPU set")
    if not args.runner.is_file() or not args.bundle.is_file():
        parser.error("runner and input bundle must exist")

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    host_before = cpu_state()
    gpu_before = gpu_state()
    modes = args.modes.split(",")
    if (
        not modes
        or len(set(modes)) != len(modes)
        or any(mode not in {"spawn", "pool"} for mode in modes)
    ):
        parser.error("modes must be unique values selected from spawn,pool")
    captures = {mode: {count: [] for count in workers} for mode in modes}
    paired_comparisons = {mode: {count: [] for count in workers if count != 1} for mode in modes}
    pool_comparisons = {count: [] for count in workers if count != 1}
    order = []
    for pair in range(args.pairs):
        candidate_workers = [count for count in workers if count != 1]
        if pair % 2:
            candidate_workers.reverse()
        for candidate in candidate_workers:
            mode_order = modes if (pair + candidate) % 2 == 0 else list(reversed(modes))
            mode_candidates = {}
            for mode in mode_order:
                pair_order = [1, candidate]
                if (pair + candidate + len(mode)) % 2:
                    pair_order.reverse()
                pair_samples = {}
                for position, measured_workers in enumerate(pair_order):
                    sample = execute(
                        args.runner.resolve(),
                        args.bundle.resolve(),
                        cpus,
                        measured_workers,
                        args.warmups,
                        mode,
                    )
                    sample["pair"] = pair + 1
                    sample["order_in_pair"] = position + 1
                    sample["worker_threads"] = measured_workers
                    sample["worker_mode"] = mode
                    captures[mode][measured_workers].append(sample)
                    pair_samples[measured_workers] = sample
                    order.append({"pair": pair + 1, "workers": measured_workers, "mode": mode})
                    raw_file = args.raw_dir / (
                        f"pair-{pair + 1:02d}-candidate-{candidate:02d}-"
                        f"{mode}-workers-{measured_workers}.json"
                    )
                    raw_file.write_text(json.dumps(sample, indent=2, sort_keys=True) + "\n")
                baseline_total = pair_samples[1]["stages_ns"]["total_ns"]
                candidate_total = pair_samples[candidate]["stages_ns"]["total_ns"]
                paired_comparisons[mode][candidate].append(
                    {
                        "pair": pair + 1,
                        "baseline_total_ns": baseline_total,
                        "candidate_total_ns": candidate_total,
                        "speedup": baseline_total / candidate_total,
                        "worker_mode": mode,
                        "selected_isa": pair_samples[candidate]["selected_isa"],
                        "baseline_process_wall_ns": pair_samples[1][
                            "process_wall_ns_including_startup"
                        ],
                        "candidate_process_wall_ns": pair_samples[candidate][
                            "process_wall_ns_including_startup"
                        ],
                    }
                )
                mode_candidates[mode] = pair_samples[candidate]
            if "spawn" in mode_candidates and "pool" in mode_candidates:
                spawn_sample = mode_candidates["spawn"]
                pool_sample = mode_candidates["pool"]
                pool_comparisons[candidate].append(
                    {
                        "pair": pair + 1,
                        "baseline_total_ns": spawn_sample["stages_ns"]["total_ns"],
                        "candidate_total_ns": pool_sample["stages_ns"]["total_ns"],
                        "speedup": (
                            spawn_sample["stages_ns"]["total_ns"]
                            / pool_sample["stages_ns"]["total_ns"]
                        ),
                        "worker_mode": "pool_over_spawn",
                        "selected_isa": pool_sample["selected_isa"],
                        "baseline_process_wall_ns": spawn_sample[
                            "process_wall_ns_including_startup"
                        ],
                        "candidate_process_wall_ns": pool_sample[
                            "process_wall_ns_including_startup"
                        ],
                    }
                )

    result = {
        "task": args.task,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "host_before": host_before,
        "host_after": cpu_state(),
        "gpu_before": gpu_before,
        "gpu_after": gpu_state(),
        "artifacts": {
            "runner_sha256": sha256(args.runner),
            "bundle_sha256": sha256(args.bundle),
        },
        "execution": {
            "backend": "CPU only; project-owned fixed layer-4 Inkling operator slice",
            "cuda_visible_devices": "empty",
            "affinity": cpus,
            "worker_counts": workers,
            "worker_modes": modes,
            "pairs_per_comparison": args.pairs,
            "baseline_workers": 1,
            "baseline_sample_count": (
                len(captures[modes[0]][1])
                if args.task == "P1.440" and modes == ["spawn"]
                else {mode: len(captures[mode][1]) for mode in modes}
            ),
            "warmups_per_invocation": args.warmups,
            "interleaving_order": order,
            "note": "not full-model or generated-token throughput",
        },
        "profiles": {
            mode: {str(count): summarize(captures[mode][count]) for count in workers}
            for mode in modes
        },
        "raw_sample_files": len(order),
        "paired_comparisons": {
            mode: {
                str(count): summarize_pairs(paired_comparisons[mode][count])
                for count in workers
                if count != 1
            }
            for mode in modes
        },
        "pool_over_spawn_comparisons": {
            str(count): summarize_pairs(pool_comparisons[count])
            for count in workers
            if count != 1 and "spawn" in modes and "pool" in modes
        },
        "scope": "fixed 8-position, 64-route layer-4 expert FFN capture",
        "claim": "thread-scaling measurement only; no whole-model performance claim",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
