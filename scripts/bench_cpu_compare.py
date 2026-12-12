#!/usr/bin/env python3
"""Randomized paired fixed-token CPU benchmark for two or more model files."""

import argparse
import hashlib
import json
import pathlib
import random
import re
import resource
import subprocess
import time

from bench_cpu_baseline import cpu_inventory, git_state, host_cpu_stats, loadavg, sha256
from cpu_dispatch_report import collect_cpu_dispatch_report


def candidate(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("candidate must be NAME=MODEL_PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("candidate must be NAME=MODEL_PATH")
    return name, pathlib.Path(path).resolve()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True)
    ap.add_argument(
        "--candidate",
        action="append",
        type=candidate,
        required=True,
        help="repeat NAME=MODEL_PATH for each paired candidate",
    )
    ap.add_argument("--output", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--source-commit", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--build-flags", default="")
    ap.add_argument("--policy", action="append", required=True, help="repeat NAME=CPUSET")
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--prompt-token-ids", required=True)
    ap.add_argument("--generation-tokens", type=int, default=16)
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--seed", type=int, default=1404)
    a = ap.parse_args()

    binary = pathlib.Path(a.bin).resolve()
    if not binary.is_file() or any(not path.is_file() for _, path in a.candidate):
        ap.error("binary and candidate model paths must exist")
    cpu_dispatch = collect_cpu_dispatch_report(binary)
    names = [name for name, _ in a.candidate]
    if len(set(names)) != len(names) or len(names) < 2:
        ap.error("provide at least two candidates with unique names")
    policies = []
    for value in a.policy:
        if "=" not in value:
            ap.error("policy must be NAME=CPUSET")
        name, cpuset = value.split("=", 1)
        if not name or not cpuset:
            ap.error("policy must be NAME=CPUSET")
        policies.append((name, cpuset))
    threads = [int(value) for value in a.threads.split(",")]
    prompt_ids = [int(value) for value in a.prompt_token_ids.split(",") if value]
    if min(threads) < 1 or not prompt_ids or a.repetitions < 1 or a.generation_tokens < 1:
        ap.error("threads, prompt IDs, repetitions and generation length must be positive")

    profiles = [(policy, cpuset, count) for policy, cpuset in policies for count in threads]
    schedule = [
        (name, path, policy, cpuset, count, rep)
        for name, path in a.candidate
        for policy, cpuset, count in profiles
        for rep in range(1, a.repetitions + 1)
    ]
    random.Random(a.seed).shuffle(schedule)

    def run_one(name, model, policy, cpuset, count, repetition, warmup=False):
        cmd = ["taskset", "-c", cpuset, "nice", "-n", str(a.nice)]
        if pathlib.Path("/usr/bin/time").is_file():
            cmd.extend(["/usr/bin/time", "-f", "TIME,%e,%U,%S,%P,%M"])
        cmd.extend(
            [
                str(binary),
                "-m",
                str(model),
                "--raw",
                "--tokens",
                ",".join(map(str, prompt_ids)),
                "-n",
                str(a.generation_tokens),
                "-t",
                str(count),
                "--print-tokens",
            ]
        )
        before, la_before = host_cpu_stats(), loadavg()
        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        started = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=900)
        elapsed = time.perf_counter() - started
        after, la_after = host_cpu_stats(), loadavg()
        if proc.returncode:
            raise RuntimeError(
                f"{name}/{policy}/{count}/{repetition} failed: {proc.stderr[-1000:]}"
            )
        decode = re.search(r"decode\s*:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s", proc.stderr)
        generated = re.search(r"GEN_TOKENS:([^\r\n]*)", proc.stderr)
        prefill = re.search(r"prefill: ([^\r\n]+)", proc.stderr)
        timing = re.search(r"TIME,([^\r\n]+)", proc.stderr)
        ids = [value for value in generated.group(1).split(",") if value] if generated else []
        if not decode or not prefill or len(ids) != a.generation_tokens:
            raise RuntimeError(
                f"{name}/{policy}/{count}/{repetition} generated {len(ids)} tokens; expected "
                f"{a.generation_tokens}: {proc.stderr[-800:]}"
            )
        cpu_busy = {}
        for cpu, (total, idle) in before.items():
            if cpu in after:
                dt = after[cpu][0] - total
                if dt > 0:
                    cpu_busy[cpu] = round(100 * (1 - (after[cpu][1] - idle) / dt), 2)
        usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        process_time = None
        if timing:
            values = timing.group(1).split(",")
            process_time = {
                "elapsed_s": float(values[0]),
                "user_s": float(values[1]),
                "system_s": float(values[2]),
                "cpu_percent": values[3],
                "max_rss_kb": int(values[4]),
            }
        else:
            user_s = usage_after.ru_utime - usage_before.ru_utime
            system_s = usage_after.ru_stime - usage_before.ru_stime
            process_time = {
                "elapsed_s": elapsed,
                "user_s": user_s,
                "system_s": system_s,
                "cpu_percent": 100 * (user_s + system_s) / elapsed,
                "max_rss_kb": int(usage_after.ru_maxrss),
            }
        return {
            "candidate": name,
            "policy": policy,
            "affinity": cpuset,
            "threads": count,
            "repetition": repetition,
            "warmup": warmup,
            "decode_tokens": int(decode.group(1)),
            "decode_ms": float(decode.group(2)),
            "decode_tok_s": float(decode.group(3)),
            "prefill": prefill.group(1),
            "wall_s": elapsed,
            "process_time": process_time,
            "loadavg_before": la_before,
            "loadavg_after": la_after,
            "host_per_cpu_busy_percent": cpu_busy,
            "generated_ids_sha256": hashlib.sha256(generated.group(1).encode()).hexdigest(),
        }

    runs, warmup_rows = [], []
    for name, model in a.candidate:
        for index in range(a.warmups):
            policy, cpuset, count = profiles[0]
            warmup_rows.append(run_one(name, model, policy, cpuset, count, index + 1, True))
    for name, model, policy, cpuset, count, rep in schedule:
        runs.append(run_one(name, model, policy, cpuset, count, rep))

    summaries = {}
    for name, _ in a.candidate:
        for policy, cpuset, count in profiles:
            values = sorted(
                row["decode_tok_s"]
                for row in runs
                if row["candidate"] == name and row["policy"] == policy and row["threads"] == count
            )
            mid = len(values) // 2
            median = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
            summaries[f"{name}/{policy}/threads={count}"] = {
                "runs": len(values),
                "median_tok_s": median,
                "min_tok_s": values[0],
                "max_tok_s": values[-1],
                "range_tok_s": values[-1] - values[0],
            }
    manifest = {
        "schema": "llm.asm.cpu-paired-benchmark.v1",
        "run_id": a.run_id,
        "host": __import__("platform").node(),
        "os": __import__("platform").platform(),
        "kernel": __import__("platform").release(),
        "cpu": cpu_inventory(),
        "cpu_dispatch": cpu_dispatch,
        "git": git_state(),
        "allowed_cpus": sorted(host_cpu_stats()),
        "binary": str(binary),
        "binary_sha256": sha256(binary),
        "source_commit": a.source_commit,
        "backend": a.backend,
        "build_flags": a.build_flags,
        "candidates": [
            {
                "name": name,
                "model": str(path),
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for name, path in a.candidate
        ],
        "prompt_token_ids": prompt_ids,
        "prompt_ids_sha256": hashlib.sha256(",".join(map(str, prompt_ids)).encode()).hexdigest(),
        "generation_tokens": a.generation_tokens,
        "threads": threads,
        "policies": {name: cpuset for name, cpuset in policies},
        "repetitions_per_profile": a.repetitions,
        "warmups_per_candidate": a.warmups,
        "schedule_seed": a.seed,
        "schedule_order": "seeded randomized across candidate/profile/repetition",
        "nice": a.nice,
        "limitations": [
            "Shared-host activity affects throughput; inspect each run's load/CPU samples.",
            "Fixed-token result does not establish broader quality or task performance.",
            "CPU-only; no GPU or adapter execution.",
        ],
        "summary": summaries,
        "warmups": warmup_rows,
        "runs": runs,
    }
    output = pathlib.Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
