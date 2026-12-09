#!/usr/bin/env python3
"""Validate the pinned upstream Qwen4 64/16 CPU thread sweep evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import TypedDict

THREAD_COUNTS = (1, 2, 4, 6, 12)
MODEL_SHA256 = "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d"
NGRAM_SHA256 = "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"
RUNTIME_SHA256 = "dde7bb1394075cc07db042c5735c8ac8455d04f38f155891e617a748545ff6da"
RUNTIME_SOURCE_SHA256 = (
    "97f7b3d4d6a889d0c67f6f1298eb47f729976cf3c68190aaea52e3ecd886b5d6"
)


class RunSummary(TypedDict):
    threads: int
    elapsed_seconds: float
    prefill_tok_s: float
    prefill_stddev_tok_s: float
    prefill_samples_tok_s: list[float]
    decode_tok_s: float
    decode_stddev_tok_s: float
    decode_samples_tok_s: list[float]
    peak_sampled_cpu_percent: float
    peak_sampled_rss_bytes: int


def parse_pidstat(path: Path) -> tuple[float, int]:
    cpu_samples: list[float] = []
    rss_samples: list[int] = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 9 or fields[-1] != "llama-bench":
            continue
        if fields[-4].isdigit() and int(fields[-4]) > 100_000:
            rss_samples.append(int(fields[-3]))
        elif fields[-4].replace(".", "", 1).isdigit():
            cpu_samples.append(float(fields[-3]))
    if not cpu_samples or not rss_samples:
        raise ValueError(f"missing CPU or RSS samples in {path}")
    return max(cpu_samples), max(rss_samples) * 1024


def load_run(root: Path, threads: int) -> RunSummary:
    stem = f"t{threads}"
    metadata = dict(
        line.split("=", 1) for line in (root / f"{stem}.meta").read_text().splitlines()
    )
    if metadata.get("threads") != str(threads) or metadata.get("exit_status") != "0":
        raise ValueError(f"{stem}: unsuccessful or mismatched thread arm")
    rows = [
        json.loads(line) for line in (root / f"{stem}.jsonl").read_text().splitlines()
    ]
    prefill = [row for row in rows if row["n_prompt"] == 64 and row["n_gen"] == 0]
    decode = [row for row in rows if row["n_prompt"] == 0 and row["n_gen"] == 16]
    if len(prefill) != 1 or len(decode) != 1:
        raise ValueError(
            f"{stem}: expected one 64-token prefill and 16-token decode record"
        )
    pre, dec = prefill[0], decode[0]
    for row in (pre, dec):
        if (
            row["n_threads"] != threads
            or row["n_gpu_layers"] != 0
            or row["build_commit"] != "72a780e"
            or row["model_size"] != 56_487_824_896
            or row["model_type"] != "qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw"
        ):
            raise ValueError(f"{stem}: workload/runtime/model identity mismatch")
        if row["type_k"] != "f16" or row["type_v"] != "f16":
            raise ValueError(f"{stem}: KV type differs from fixed workload")
    if len(pre["samples_ts"]) != 3 or len(dec["samples_ts"]) != 3:
        raise ValueError(f"{stem}: expected three timing repetitions per metric")
    peak_cpu, peak_rss = parse_pidstat(root / f"{stem}.pidstat")
    return {
        "threads": threads,
        "elapsed_seconds": round(float(metadata["elapsed_seconds"]), 3),
        "prefill_tok_s": pre["avg_ts"],
        "prefill_stddev_tok_s": pre["stddev_ts"],
        "prefill_samples_tok_s": pre["samples_ts"],
        "decode_tok_s": dec["avg_ts"],
        "decode_stddev_tok_s": dec["stddev_ts"],
        "decode_samples_tok_s": dec["samples_ts"],
        "peak_sampled_cpu_percent": peak_cpu,
        "peak_sampled_rss_bytes": peak_rss,
    }


def gpu_rows(path: Path) -> list[list[str]]:
    with path.open(newline="") as handle:
        return [[field.strip() for field in row] for row in csv.reader(handle)]


def make_manifest(root: Path) -> dict[str, object]:
    if (root / "runtime-sha256.txt").read_text().split()[0] != RUNTIME_SHA256:
        raise ValueError("upstream runtime binary hash differs from pinned run")
    if (root / "model-sha256.txt").read_text().split()[0] != MODEL_SHA256:
        raise ValueError("model shard hash differs from P0.19f")
    companion = (root / "model-companion.txt").read_text()
    if (
        NGRAM_SHA256 not in companion
        or "resolved_size_bytes=40960917696" not in companion
        or "IQ3_XXS-00002-of-00002.gguf -> ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
        not in companion
    ):
        raise ValueError("pinned BF16 n-gram companion identity is missing")
    runtime_source = (root / "runtime-source.txt").read_text()
    if (
        RUNTIME_SOURCE_SHA256 not in runtime_source
        or "commit=72a780e6a6b5e64aee96379f67765760003d7948" not in runtime_source
        or "prompt_policy=synthetic vocabulary token IDs from std::rand"
        not in runtime_source
    ):
        raise ValueError("upstream benchmark source identity is missing")
    before_gpus = gpu_rows(root / "gpu-before.csv")
    after_gpus = gpu_rows(root / "gpu-after.csv")
    before_processes = (root / "processes-before.csv").read_text()
    after_processes = (root / "processes-after.csv").read_text()
    if before_gpus[0][1] != after_gpus[0][1] or before_gpus[0][2] != after_gpus[0][2]:
        raise ValueError("GPU0 identity/allocation changed during CPU-only sweep")
    if (
        before_gpus[1][1] != after_gpus[1][1]
        or before_gpus[1][2] != "0 MiB"
        or after_gpus[1][2] != "0 MiB"
    ):
        raise ValueError("GPU1 identity/allocation changed during CPU-only sweep")
    if before_processes != after_processes:
        raise ValueError("GPU compute process set changed during CPU-only sweep")
    for gpu_row in (*before_gpus, *after_gpus):
        if gpu_row[3] != "0 %":
            raise ValueError("GPU utilization was nonzero in the before/after snapshot")
    runner = (root / "run.sh").read_text()
    if (
        "CUDA_VISIBLE_DEVICES=" not in runner
        or "-p 64 -n 16 -r 3" not in runner
        or "-ngl 0" not in runner
        or "timeout 900" not in runner
    ):
        raise ValueError(
            "runner does not match the recorded CPU-only workload controls"
        )
    runs = [load_run(root, threads) for threads in THREAD_COUNTS]
    return {
        "task": "P4.5d",
        "host": "Dell Precision T5500 / Xeon X5675, 6 physical cores / 12 logical CPUs",
        "affinity": "taskset -c 0-11; each setting uses the configured llama-bench thread count",
        "runtime": "upstream llama.cpp 1.1.0-dev commit 72a780e",
        "runtime_source_commit": "72a780e6a6b5e64aee96379f67765760003d7948",
        "runtime_source_sha256": RUNTIME_SOURCE_SHA256,
        "runtime_sha256": RUNTIME_SHA256,
        "model": "ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS",
        "model_shard_1_sha256": MODEL_SHA256,
        "model_shard_2_sha256": NGRAM_SHA256,
        "model_shard_2_hash_reused_from": "P0.19f/P4.2; not recomputed during this run",
        "runtime_reported_model_bytes": 56_487_824_896,
        "workload": "llama-bench -p 64 -n 16 -r 3 -ngl 0; batch 512; ubatch 128; F16 KV",
        "prompt_policy": "synthetic vocabulary IDs; fresh process per arm restarts the unseeded std::rand stream",
        "warmup_policy": "one full prompt and one generation warmup per record, confirmed in pinned source",
        "cuda_visible_devices": "empty",
        "gpu0_before": before_gpus[0],
        "gpu0_after": after_gpus[0],
        "gpu1_before": before_gpus[1],
        "gpu1_after": after_gpus[1],
        "gpu_compute_processes_unchanged": True,
        "runs": runs,
        "limitations": [
            "upstream llama.cpp reference only; this is not llm.asm Qwen4 support",
            "model produces throughput data but this is not a quality or logit-parity test",
            "pidstat CPU/RSS values are one-second sampled peaks",
            "CPU temperature, effective clock and package power were not sampled during the run",
            "BF16 n-gram shard hash was previously validated and not rehashed during this run",
            "GPU0 retained the user's hosted server allocation; no GPU backend was exercised",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    manifest = make_manifest(args.evidence)
    destination = args.evidence / "manifest.json"
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.write:
        destination.write_text(rendered)
    elif not destination.exists() or destination.read_text() != rendered:
        raise SystemExit(
            "manifest missing or stale; run with --write, then verify again"
        )
    runs = manifest["runs"]
    assert isinstance(runs, list)
    best_decode = max(runs, key=lambda run: run["decode_tok_s"])
    print(
        f"validated {len(runs)} thread settings; best prefill/decode at "
        f"{best_decode['threads']} threads"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
