#!/usr/bin/env python3
"""Verify the preserved P2.13i T5500 CPU/Volta refresh evidence."""

import csv
import hashlib
import json
import math
import re
import struct
from pathlib import Path

ROOT = Path("docs/history/evidence/2026-12-09-p2-13i-t5500-current-source-refresh")
MODEL_SHA256 = "20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8"
GPU_UUID = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"
EXPECTED_TOKENS = "70293,14324,7269,6172,65192,44378,553,3070"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def generated_tokens(path: Path) -> str:
    match = re.search(r"^GEN_TOKENS:([0-9,]+)$", path.read_text(encoding="utf-8"), re.M)
    if not match:
        raise SystemExit(f"missing generated token sequence in {path.name}")
    return match.group(1)


def read_logits(path: Path) -> list[float]:
    payload = path.read_bytes()
    if len(payload) != 151_936 * 4:
        raise SystemExit(f"unexpected logits payload size in {path.name}")
    values = struct.unpack(f"<{len(payload) // 4}f", payload)
    if not all(math.isfinite(value) for value in values):
        raise SystemExit(f"non-finite logits in {path.name}")
    return values


def logsumexp(values: list[float]) -> float:
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def measured_speeds(path: Path) -> tuple[float, float]:
    output = path.read_text(encoding="utf-8")
    prefill = re.search(r"prefill: 22 tok in [0-9.]+ ms \(([0-9.]+) tok/s\)", output)
    decode = re.search(r"decode : 8 tok in [0-9.]+ ms \(([0-9.]+) tok/s", output)
    if prefill is None or decode is None:
        raise SystemExit(f"missing throughput fields in {path.name}")
    return float(prefill.group(1)), float(decode.group(1))


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["task"] != "P2.13i"
        or manifest["source"]["branch"] != "planning/inkling-cpu-quant-hybrid-autotune"
    ):
        raise SystemExit("source/task identity mismatch")
    if manifest["model"]["sha256"] != MODEL_SHA256:
        raise SystemExit("model identity mismatch")
    if manifest["host"]["gpu1"]["uuid"] != GPU_UUID:
        raise SystemExit("GPU1 UUID mismatch")
    if manifest["artifacts"]["cpu_binary_sha256"] != sha256(ROOT / "asm-llm-safe.bin"):
        raise SystemExit("SAFE_CPU binary hash mismatch")
    if manifest["artifacts"]["gpu_binary_sha256"] != sha256(ROOT / "asm-llm-gpu-volta.bin"):
        raise SystemExit("Volta binary hash mismatch")
    if (
        not manifest["artifacts"]["cpu_binary_matches_prior"]
        or not manifest["artifacts"]["gpu_binary_matches_prior"]
    ):
        raise SystemExit("runtime binaries differ from the previous verified current-source build")
    if sha256(ROOT / "source-archive.tar.gz") != manifest["source"]["source_archive_sha256"]:
        raise SystemExit("source archive hash mismatch")
    if sha256(ROOT / "build-artifacts.tar.gz") != manifest["source"]["artifact_archive_sha256"]:
        raise SystemExit("build artifact archive hash mismatch")

    cpu_tokens = generated_tokens(ROOT / "cpu6.log")
    if cpu_tokens != EXPECTED_TOKENS:
        raise SystemExit("CPU output does not match the pinned golden token sequence")
    cpu_logits = read_logits(ROOT / "cpu6-logits.bin")
    gpu_prefill = []
    gpu_decode = []
    for run in range(1, 4):
        output = generated_tokens(ROOT / f"gpu-{run}.log")
        if output != cpu_tokens:
            raise SystemExit(f"GPU run {run} token mismatch")
        prefill, decode = measured_speeds(ROOT / f"gpu-{run}.log")
        gpu_prefill.append(prefill)
        gpu_decode.append(decode)
        gpu_logits = read_logits(ROOT / f"gpu-{run}-logits.bin")
        differences = [a - b for a, b in zip(cpu_logits, gpu_logits, strict=True)]
        max_abs = max(abs(value) for value in differences)
        rmse = math.sqrt(sum(value * value for value in differences) / len(differences))
        dot = sum(a * b for a, b in zip(cpu_logits, gpu_logits, strict=True))
        norm_a = math.sqrt(sum(value * value for value in cpu_logits))
        norm_b = math.sqrt(sum(value * value for value in gpu_logits))
        cosine = dot / (norm_a * norm_b)
        log_z_cpu = logsumexp(cpu_logits)
        log_z_gpu = logsumexp(gpu_logits)
        logp = [value - log_z_cpu for value in cpu_logits]
        logq = [value - log_z_gpu for value in gpu_logits]
        kl = sum(math.exp(lp) * (lp - lq) for lp, lq in zip(logp, logq, strict=True))
        expected = manifest["cpu_gpu_parity"][run - 1]
        if max_abs > 3.1e-5 or rmse > 6.1e-6:
            raise SystemExit(f"GPU run {run} logits differ from CPU beyond the recorded tolerance")
        if abs(max_abs - expected["max_abs"]) > 1e-12 or abs(rmse - expected["rmse"]) > 1e-12:
            raise SystemExit(f"GPU run {run} parity summary differs from logits")
        if abs(cosine - expected["cosine"]) > 1e-12 or abs(kl - expected["kl_cpu_to_gpu"]) > 1e-13:
            raise SystemExit(f"GPU run {run} cosine/KL summary differs from logits")

    gpu_summary = manifest["execution"]["gpu"]
    if sorted(gpu_prefill)[1] != gpu_summary["median_prefill_tok_s"]:
        raise SystemExit("GPU prefill median differs from the three raw runs")
    if sorted(gpu_decode)[1] != gpu_summary["median_decode_tok_s"]:
        raise SystemExit("GPU decode median differs from the three raw runs")

    samples = list(csv.reader((ROOT / "gpu-telemetry.csv").open(encoding="utf-8")))
    if len(samples) != manifest["execution"]["gpu"]["sample_count"]:
        raise SystemExit("GPU telemetry sample count mismatch")
    for row in samples:
        if row[4].strip() != "150.00 W":
            raise SystemExit("GPU power cap changed during a sampled run")
        if float(row[3].strip().split()[0]) > 150.0:
            raise SystemExit("sampled GPU power exceeded the configured limit")
    post = (ROOT / "t5500-post-run.txt").read_text(encoding="utf-8")
    if "1, Tesla V100-SXM2-16GB, " + GPU_UUID + ", 0 MiB, 0 %," not in post:
        raise SystemExit("GPU1 did not return to idle in the post-run snapshot")
    if "0, Tesla V100-SXM2-16GB, GPU-cdc2564a-ac60-dcd0-0664-580086167182, 14889 MiB" not in post:
        raise SystemExit("GPU0 hosted allocation differs from the recorded unchanged state")
    if "lock_available=yes" not in post:
        raise SystemExit("T5500 GPU lock was not released")
    print(
        "P2.13i evidence verified: three GPU1 repeats, exact tokens, 151,936-logit parity, cap and cleanup"
    )


if __name__ == "__main__":
    main()
