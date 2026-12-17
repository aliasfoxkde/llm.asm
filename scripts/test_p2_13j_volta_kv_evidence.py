#!/usr/bin/env python3
"""Verify preserved T5500 FP32/KV8/KV16 Volta comparison evidence."""

import csv
import json
import re
import statistics
from pathlib import Path

import numpy as np
import pytest
from bench_helpers import sha256

ROOT = Path("docs/history/evidence/2026-12-09-p2-13j-volta-kv-variants")
EXPECTED_MODEL_SHA256 = "20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8"
EXPECTED_UUID = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"
EXPECTED_TOKENS = "70293,14324,7269,6172,65192,44378,553,3070"


def token_output(path: Path) -> str:
    match = re.search(r"^GEN_TOKENS:([0-9,]+)$", path.read_text(encoding="utf-8"), re.M)
    if match is None:
        raise SystemExit(f"missing generated token IDs in {path.name}")
    return match.group(1)


def speeds(path: Path) -> tuple[float, float]:
    output = path.read_text(encoding="utf-8")
    prefill = re.search(r"prefill: 22 tok in [0-9.]+ ms \(([0-9.]+) tok/s\)", output)
    decode = re.search(r"decode : 8 tok in [0-9.]+ ms \(([0-9.]+) tok/s", output)
    if prefill is None or decode is None:
        raise SystemExit(f"throughput fields missing from {path.name}")
    return float(prefill.group(1)), float(decode.group(1))


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    ref = reference.astype(np.float64)
    got = candidate.astype(np.float64)
    delta = ref - got
    cosine = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got)))

    def logsumexp(values: np.ndarray) -> float:
        maximum = float(np.max(values))
        return maximum + float(np.log(np.exp(values - maximum).sum()))

    logp = ref - logsumexp(ref)
    logq = got - logsumexp(got)
    return {
        "logits_count": int(ref.size),
        "cosine": cosine,
        "max_abs": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
        "kl_fp32_to_variant": float(np.sum(np.exp(logp) * (logp - logq))),
        "top1_match": int(np.argmax(ref)) == int(np.argmax(got)),
    }


def close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if abs(actual - expected) > tolerance:
        raise SystemExit(f"{label} differs from the raw artifact: {actual} != {expected}")


def verify_telemetry(manifest: dict) -> None:
    all_rows = []
    for capture in manifest["telemetry"]["captures"]:
        rows = list(csv.reader((ROOT / capture["file"]).open(encoding="utf-8")))
        if len(rows) != capture["sample_count"]:
            raise SystemExit(f"{capture['file']} sample count mismatch")
        for row in rows:
            power = float(row[3].strip().split()[0])
            limit = float(row[4].strip().split()[0])
            if limit != 150.0 or power > limit:
                raise SystemExit("GPU power sample exceeded or changed the configured cap")
        all_rows.extend(rows)
    if len(all_rows) != manifest["telemetry"]["sample_count"]:
        raise SystemExit("combined telemetry sample count mismatch")
    if (
        max(float(row[3].strip().split()[0]) for row in all_rows)
        != manifest["telemetry"]["max_power_w"]
    ):
        raise SystemExit("combined sampled maximum power mismatch")
    post = (ROOT / "t5500-post-run.txt").read_text(encoding="utf-8")
    if "1, Tesla V100-SXM2-16GB, " + EXPECTED_UUID + ", 0 MiB, 0 %," not in post:
        raise SystemExit("GPU1 did not return to idle")
    if "0, Tesla V100-SXM2-16GB, GPU-cdc2564a-ac60-dcd0-0664-580086167182, 14889 MiB" not in post:
        raise SystemExit("GPU0 hosted allocation changed")
    if "lock_available=yes" not in post:
        raise SystemExit("GPU lock was not released")


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if manifest["task"] != "P2.13j" or manifest["device"]["uuid"] != EXPECTED_UUID:
        raise SystemExit("task/device identity mismatch")
    if manifest["model"]["sha256"] != EXPECTED_MODEL_SHA256:
        raise SystemExit("model identity mismatch")
    if (
        manifest["execution"]["context_tokens"] != 256
        or manifest["execution"]["repetitions_per_variant"] != 3
    ):
        raise SystemExit("workload dimensions/repeat count mismatch")
    if manifest["execution"]["gpu_uuid_visibility"] != [EXPECTED_UUID]:
        raise SystemExit("GPU visibility was not restricted to physical GPU1")
    if (
        sha256(ROOT / "makefile-variant-targets.patch")
        != manifest["source"]["makefile_variant_rules_patch_sha256"]
    ):
        raise SystemExit("Makefile target patch hash mismatch")
    if sha256(Path("shared/gpu.asm")) != manifest["source"]["shared_gpu_asm_sha256"]:
        raise SystemExit("GPU assembly source identity mismatch")
    if token_output(ROOT / "cpu6.log") != EXPECTED_TOKENS:
        raise SystemExit("CPU reference token sequence mismatch")

    reference = np.fromfile(ROOT / "fp32-gpu-reference-logits.bin", dtype=np.float32)
    if reference.size != 151_936 or not np.isfinite(reference).all():
        raise SystemExit("FP32 reference logits payload invalid")
    for variant in ("kv8", "kv16"):
        entry = manifest["variants"][variant]
        binary = ROOT / f"asm-llm-gpu-volta-{variant}"
        obj = ROOT / f"gpu-{variant}.o"
        if sha256(binary) != entry["binary_sha256"] or sha256(obj) != entry["gpu_object_sha256"]:
            raise SystemExit(f"{variant} artifact identity mismatch")
        if entry["generated_tokens"] != EXPECTED_TOKENS or not entry["repeat_logits_bitwise_equal"]:
            raise SystemExit(f"{variant} output repeat/golden mismatch")
        prefill_values = []
        decode_values = []
        logits_repeats = []
        for pair in range(1, 4):
            fp32_log = ROOT / f"matched-fp32-{pair}.log"
            variant_log = ROOT / f"matched-{variant}-{pair}.log"
            if (
                token_output(fp32_log) != EXPECTED_TOKENS
                or token_output(variant_log) != EXPECTED_TOKENS
            ):
                raise SystemExit(f"{variant} pair {pair} token mismatch")
            fp32_logits = np.fromfile(ROOT / f"matched-fp32-{pair}-logits.bin", dtype=np.float32)
            got = np.fromfile(ROOT / f"matched-{variant}-{pair}-logits.bin", dtype=np.float32)
            if fp32_logits.size != 151_936 or got.size != 151_936:
                raise SystemExit(f"{variant} pair {pair} logits payload size mismatch")
            if not np.isfinite(got).all() or not np.isfinite(fp32_logits).all():
                raise SystemExit(f"{variant} pair {pair} has non-finite logits")
            observed = metrics(fp32_logits, got)
            expected = entry["paired_metrics"][pair - 1]
            for key in ("cosine", "max_abs", "rmse", "kl_fp32_to_variant"):
                close(observed[key], expected[key], 1e-10, f"{variant} pair {pair} {key}")
            if observed["top1_match"] != expected["top1_match"]:
                raise SystemExit(f"{variant} pair {pair} top-1 record mismatch")
            prefill, decode = speeds(variant_log)
            prefill_values.append(prefill)
            decode_values.append(decode)
            logits_repeats.append(got)
        if not all(np.array_equal(logits_repeats[0], values) for values in logits_repeats[1:]):
            raise SystemExit(f"{variant} repeated logits are not bitwise equal")
        close(
            statistics.median(prefill_values),
            entry["median_prefill_tok_s"],
            1e-12,
            f"{variant} prefill median",
        )
        close(
            statistics.median(decode_values),
            entry["median_decode_tok_s"],
            1e-12,
            f"{variant} decode median",
        )

    verify_telemetry(manifest)
    print(
        "P2.13j evidence verified: interleaved FP32/KV8/KV16, repeated outputs, logits metrics, telemetry and cleanup"
    )


def test_p2_13j_volta_kv_evidence():
    """Pytest-collectable wrapper; skips when raw T5500 captures are absent."""
    try:
        main()
    except FileNotFoundError as exc:
        pytest.skip(f"raw evidence capture absent: {exc}")


if __name__ == "__main__":
    main()
