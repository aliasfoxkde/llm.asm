#!/usr/bin/env python3
"""Run a fixed-token CPU inference matrix under explicit CPU affinities."""

import argparse
import hashlib
import json
import pathlib
import platform
import random
import re
import resource
import subprocess
import time

from cpu_dispatch_report import collect_cpu_dispatch_report


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def host_cpu_stats():
    result = {}
    with open("/proc/stat", encoding="ascii") as f:
        for line in f:
            m = re.match(r"(cpu\d+) (.*)", line)
            if m:
                values = list(map(int, m.group(2).split()))
                result[m.group(1)] = (sum(values), values[3] + values[4])
    return result


def loadavg():
    return list(map(float, open("/proc/loadavg", encoding="ascii").read().split()[:3]))


def cpu_inventory():
    result = {
        "processor": platform.processor(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
    }
    try:
        proc = subprocess.run(["lscpu", "--json"], capture_output=True, text=True, check=True)
        result["lscpu"] = {  # type: ignore[assignment]
            item["field"].rstrip(":"): item["data"]
            for item in json.loads(proc.stdout).get("lscpu", [])
            if "field" in item and "data" in item
        }
    except (OSError, subprocess.CalledProcessError, ValueError):
        result["lscpu"] = {}  # type: ignore[assignment]
    with open("/proc/cpuinfo", encoding="ascii", errors="replace") as stream:
        for line in stream:
            if line.lower().startswith(("model name", "flags")):
                key, value = line.split(":", 1)
                result.setdefault(key.strip().lower().replace(" ", "_"), value.strip())
            if "flags" in result:
                break
    with open("/proc/meminfo", encoding="ascii") as stream:
        for line in stream:
            if line.startswith("MemTotal:"):
                result["memory_total_kib"] = int(line.split()[1])  # type: ignore[assignment]
                break
    return result


def git_state():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def parse_policy(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("policy must be NAME=CPUSET")
    name, cpus = value.split("=", 1)
    if not name or not cpus:
        raise argparse.ArgumentTypeError("policy must be NAME=CPUSET")
    return name, cpus


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--source-commit", default="unknown")
    ap.add_argument(
        "--run-id", default=None, help="manifest run ID (default: <host>-cpu-inference-baseline)"
    )
    ap.add_argument(
        "--backend", default="cpu", help="backend label, e.g. AVX2_Q8 or SCALAR_Q8_SAFE"
    )
    ap.add_argument(
        "--build-flags", default="", help="build flags recorded verbatim in the manifest"
    )
    ap.add_argument(
        "--policy",
        action="append",
        type=parse_policy,
        required=True,
        help="repeatable NAME=taskset-cpuset; run each policy at every thread count",
    )
    ap.add_argument("--threads", default="1,4,8")
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--prompt-tokens", type=int, default=128)
    ap.add_argument(
        "--prompt-token-ids",
        default="",
        help="optional explicit comma-separated token IDs; overrides --prompt-tokens",
    )
    ap.add_argument("--generation-tokens", type=int, default=32)
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--seed", type=int, default=1404)
    a = ap.parse_args()

    binary = pathlib.Path(a.bin).resolve()
    model = pathlib.Path(a.model).resolve()
    if not binary.is_file() or not model.is_file():
        ap.error("binary and model paths must exist")
    cpu_dispatch = collect_cpu_dispatch_report(binary)
    threads = [int(x) for x in a.threads.split(",")]
    if not threads or min(threads) < 1 or a.repetitions < 1 or a.warmups < 0:
        ap.error("thread counts and repetitions must be positive; warmups cannot be negative")
    policies = dict(a.policy)
    if len(policies) != len(a.policy):
        ap.error("policy names must be unique")

    input_ids = (
        [int(value) for value in a.prompt_token_ids.split(",") if value]
        if a.prompt_token_ids
        else list(range(100, 100 + a.prompt_tokens))
    )
    if not input_ids or any(value < 0 for value in input_ids):
        ap.error(
            "prompt token IDs must be a non-empty comma-separated list of non-negative integers"
        )
    token_csv = ",".join(map(str, input_ids))
    profiles = [(name, cpus, n) for name, cpus in a.policy for n in threads]
    schedule = [
        (name, cpus, n, rep) for name, cpus, n in profiles for rep in range(1, a.repetitions + 1)
    ]
    random.Random(a.seed).shuffle(schedule)

    def run_one(name, cpus, nthreads, repetition, warmup=False):
        cmd = ["taskset", "-c", cpus, "nice", "-n", str(a.nice)]
        use_external_time = pathlib.Path("/usr/bin/time").is_file()
        if use_external_time:
            cmd.extend(["/usr/bin/time", "-f", "TIME,%e,%U,%S,%P,%M"])
        cmd.extend(
            [
                str(binary),
                "-m",
                str(model),
                "--raw",
                "--tokens",
                token_csv,
                "-n",
                str(a.generation_tokens),
                "-t",
                str(nthreads),
                "--print-tokens",
            ]
        )
        before = host_cpu_stats()
        la_before = loadavg()
        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=900)
        wall = time.perf_counter() - start
        after = host_cpu_stats()
        la_after = loadavg()
        if proc.returncode:
            raise RuntimeError(
                f"{name}/{nthreads}/{repetition} exited {proc.returncode}: {proc.stderr[-1000:]}"
            )
        decode = re.search(r"decode\s*:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s", proc.stderr)
        generated = re.search(r"GEN_TOKENS:([^\r\n]*)", proc.stderr)
        prefill = re.search(r"prefill: ([^\r\n]+)", proc.stderr)
        timing = re.search(r"TIME,([^\r\n]+)", proc.stderr)
        if not all((decode, generated, prefill)) or (use_external_time and not timing):
            raise RuntimeError(
                f"missing expected timing/token output for {name}/{nthreads}/{repetition}: {proc.stderr[-1000:]}"
            )
        generated_ids = [x for x in generated.group(1).split(",") if x]  # type: ignore[union-attr]
        if len(generated_ids) != a.generation_tokens or int(decode.group(1)) != a.generation_tokens:  # type: ignore[union-attr]
            raise RuntimeError(
                f"expected {a.generation_tokens} generated tokens, got {len(generated_ids)}"
            )
        per_cpu = {}
        for cpu, (total, idle) in before.items():
            if cpu in after:
                dt = after[cpu][0] - total
                di = after[cpu][1] - idle
                if dt > 0:
                    per_cpu[cpu] = round(100 * (1 - di / dt), 2)
        usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        if timing:
            timing_values = timing.group(1).split(",")
            process_time = {
                "elapsed_s": float(timing_values[0]),
                "user_s": float(timing_values[1]),
                "system_s": float(timing_values[2]),
                "cpu_percent": timing_values[3],
                "max_rss_kb": int(timing_values[4]),
                "source": "usr-bin-time",
            }
        else:
            user_s = usage_after.ru_utime - usage_before.ru_utime
            system_s = usage_after.ru_stime - usage_before.ru_stime
            process_time = {
                "elapsed_s": round(wall, 3),
                "user_s": round(user_s, 3),
                "system_s": round(system_s, 3),
                "cpu_percent": round(100 * (user_s + system_s) / wall, 1),
                "max_rss_kb": int(usage_after.ru_maxrss),
                "source": "python-resource; max_rss is child high-water mark",
            }
        row = {
            "policy": name,
            "affinity": cpus,
            "threads": nthreads,
            "repetition": repetition,
            "warmup": warmup,
            "decode_tokens": int(decode.group(1)),  # type: ignore[union-attr]
            "decode_ms": float(decode.group(2)),  # type: ignore[union-attr]
            "decode_tok_s": float(decode.group(3)),  # type: ignore[union-attr]
            "prefill": prefill.group(1),  # type: ignore[union-attr]
            "wall_s": round(wall, 3),
            "process_time": process_time,
            "host_loadavg_before": la_before,
            "host_loadavg_after": la_after,
            "host_per_cpu_busy_percent": per_cpu,
            "generated_token_ids_sha256": hashlib.sha256(generated.group(1).encode()).hexdigest(),  # type: ignore[union-attr]
        }
        return row

    warmups = []
    for i in range(a.warmups):
        warmups.append(run_one("warmup", a.policy[0][1], threads[0], i + 1, warmup=True))
    runs = [run_one(name, cpus, n, rep) for name, cpus, n, rep in schedule]
    summary = {}
    for name, _cpus, n in profiles:
        vals = sorted(x["decode_tok_s"] for x in runs if x["policy"] == name and x["threads"] == n)
        middle = len(vals) // 2
        median = vals[middle] if len(vals) % 2 else (vals[middle - 1] + vals[middle]) / 2
        summary[f"{name}/threads={n}"] = {
            "runs": len(vals),
            "median_tok_s": round(median, 2),
            "min_tok_s": vals[0],
            "max_tok_s": vals[-1],
            "range_tok_s": round(vals[-1] - vals[0], 2),
        }
    manifest = {
        "run_id": a.run_id or f"{platform.node()}-cpu-inference-baseline",
        "host": platform.node(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "cpu": cpu_inventory(),
        "cpu_dispatch": cpu_dispatch,
        "git": git_state(),
        "allowed_cpus": sorted(host_cpu_stats().keys()),
        "binary": str(binary),
        "binary_sha256": sha256(binary),
        "model": str(model),
        "model_sha256": sha256(model),
        "source_commit": a.source_commit,
        "backend": a.backend,
        "build_flags": a.build_flags,
        "workload": {
            "prompt_token_ids": token_csv,
            "prompt_token_ids_sha256": hashlib.sha256(token_csv.encode()).hexdigest(),
            "prompt_tokens": len(input_ids),
            "generation_tokens": a.generation_tokens,
            "repetitions_per_profile": a.repetitions,
            "warmup_runs": a.warmups,
            "temperature": 0,
            "schedule_seed": a.seed,
        },
        "measurement": {
            "nice": a.nice,
            "per_cpu_busy_percent_scope": "whole host /proc/stat delta; includes unrelated activity",
            "order": "seeded randomized schedule",
            "clock": "binary-reported decode timing",
            "limitations": [
                "Shared-host load affects timings and per-CPU busy percentages.",
                "Fixed-token throughput does not establish model quality or application suitability.",
                "CPU-only run; no GPU execution or model adapter evaluation.",
            ],
        },
        "policies": dict(a.policy),
        "threads": threads,
        "summary": summary,
        "warmups": warmups,
        "runs": runs,
    }
    pathlib.Path(a.output).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": a.output, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
