#!/usr/bin/env python3
"""Validate and summarize the pinned upstream Qwen4 CPU thread sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

THREAD_COUNTS = (1, 2, 4, 6, 12)
EXPECTED_MODEL_SHA256 = (
    "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d"
)


def read_kv(path: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )


def parse_pidstat(path: Path) -> tuple[float, int]:
    cpu_samples: list[float] = []
    rss_samples: list[int] = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if "llama-bench" not in line:
            continue
        if fields[-1] != "llama-bench" or len(fields) < 9:
            continue
        if fields[-4].isdigit() and int(fields[-4]) > 100_000:
            rss_samples.append(int(fields[-3]))
        elif fields[-4].replace(".", "", 1).isdigit():
            cpu_samples.append(float(fields[-3]))
    if not cpu_samples or not rss_samples:
        raise ValueError(f"missing CPU or RSS samples in {path}")
    return max(cpu_samples), max(rss_samples) * 1024


def load_run(root: Path, threads: int) -> dict[str, object]:
    stem = f"t{threads}"
    metadata = read_kv(root / f"{stem}.meta")
    if metadata.get("threads") != str(threads) or metadata.get("exit_status") != "0":
        raise ValueError(f"{stem}: thread count or successful exit mismatch")
    rows = [
        json.loads(line) for line in (root / f"{stem}.jsonl").read_text().splitlines()
    ]
    prefill = [row for row in rows if row["n_prompt"] == 1 and row["n_gen"] == 0]
    decode = [row for row in rows if row["n_prompt"] == 0 and row["n_gen"] == 16]
    if len(prefill) != 1 or len(decode) != 1:
        raise ValueError(f"{stem}: expected one prefill and one decode summary")
    record = prefill[0]
    for row in rows:
        for key in (
            "build_commit",
            "model_size",
            "model_type",
            "n_threads",
            "n_gpu_layers",
        ):
            if row[key] != record[key]:
                raise ValueError(f"{stem}: inconsistent benchmark identity field {key}")
    if record["n_threads"] != threads or record["n_gpu_layers"] != 0:
        raise ValueError(f"{stem}: unexpected thread count or GPU layer offload")
    if record["model_size"] != 56_487_824_896:
        raise ValueError(f"{stem}: unexpected model artifact size")
    cpu_peak, rss_peak = parse_pidstat(root / f"{stem}.pidstat")
    elapsed = float(metadata["elapsed_seconds"])
    return {
        "threads": threads,
        "elapsed_seconds": round(elapsed, 4),
        "prefill_1_token_tok_s": record["avg_ts"],
        "prefill_stddev_tok_s": record["stddev_ts"],
        "decode_16_tokens_tok_s": decode[0]["avg_ts"],
        "decode_stddev_tok_s": decode[0]["stddev_ts"],
        "decode_repetitions_tok_s": decode[0]["samples_ts"],
        "peak_sampled_cpu_percent": cpu_peak,
        "peak_sampled_rss_bytes": rss_peak,
    }


def make_manifest(root: Path) -> dict[str, object]:
    digest_line = (root / "model-sha256.txt").read_text().split()
    if digest_line[0] != EXPECTED_MODEL_SHA256:
        raise ValueError("model checksum does not match the pinned P0.19f artifact")
    runtime_digest = (root / "runtime-sha256.txt").read_text().split()[0]
    if not (root / "gpu-before.csv").exists() or not (root / "gpu-after.csv").exists():
        raise ValueError("missing GPU isolation snapshots")
    return {
        "task": "P4.5c",
        "host": "Dell Precision T5500",
        "cpu": "Intel Xeon X5675; affinity restricted to logical CPUs 0-11",
        "model": "ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS",
        "model_sha256": EXPECTED_MODEL_SHA256,
        "model_shard_1_bytes": 15_537_914_144,
        "runtime_reported_model_bytes": 56_487_824_896,
        "runtime": "upstream llama.cpp 1.1.0-dev commit 72a780e",
        "runtime_sha256": runtime_digest,
        "cuda_visible_devices": "empty",
        "gpu_layers": 0,
        "workload": "-p 1 -n 16 -r 3; F16 KV; batch 512; ubatch 128",
        "runs": [load_run(root, count) for count in THREAD_COUNTS],
        "limitations": [
            "Upstream llama.cpp reference only; does not establish llm.asm Qwen4 support.",
            "One-token prefill is not representative of prompt throughput.",
            "Sampled CPU and RSS peaks are observations, not whole-run integrals.",
            "This thread sweep does not qualify sustained GPU power or the P0.7 physical power path.",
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
    runs = cast(list[dict[str, object]], manifest["runs"])
    best = max(runs, key=lambda run: float(str(run["decode_16_tokens_tok_s"])))
    print(
        f"validated {len(runs)} thread settings; best decode: {best['threads']} threads"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
