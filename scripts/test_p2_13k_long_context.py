#!/usr/bin/env python3
"""Verify the preserved P2.13k context-1024 CPU/Volta parity evidence."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path("docs/history/evidence/2026-12-09-p2-13k-long-context")
EXPECTED_MODEL_SHA256 = "20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8"
EXPECTED_PROMPT_SHA256 = "94cef39181ac43ef57eb3489dca1b05edbbc689d04c86610ce5a9c3a281c3b30"
EXPECTED_TOKENS = "49,18793,12,19,23,17,16"
EXPECTED_UUID = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_run(name: str, entry: dict) -> None:
    output = (ROOT / f"{name}.log").read_text(encoding="utf-8")
    tokens = re.search(r"^GEN_TOKENS:([0-9,]+)$", output, re.M)
    if tokens is None or tokens.group(1) != EXPECTED_TOKENS:
        raise SystemExit(f"{name} generated token IDs differ")
    if "RIVER-4821" not in output:
        raise SystemExit(f"{name} did not produce the expected answer")
    prompt_ids = re.search(r"^PROMPT_TOKENS:([0-9,]+)$", output, re.M)
    if prompt_ids is None or len(prompt_ids.group(1).split(",")) != 567:
        raise SystemExit(f"{name} did not process the expected 567-token prompt")
    if entry["generated_token_ids"] != EXPECTED_TOKENS or not entry["expected_answer_present"]:
        raise SystemExit(f"{name} manifest output mismatch")
    if sha256(ROOT / f"{name}.time") == hashlib.sha256(b"").hexdigest():
        raise SystemExit(f"{name} timing record is empty")


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if manifest["task"] != "P2.13k" or manifest["model"]["sha256"] != EXPECTED_MODEL_SHA256:
        raise SystemExit("task/model identity mismatch")
    if (
        sha256(ROOT / "prompt.txt") != EXPECTED_PROMPT_SHA256
        or manifest["prompt"]["sha256"] != EXPECTED_PROMPT_SHA256
    ):
        raise SystemExit("prompt identity mismatch")
    if manifest["prompt"]["tokens"] != 567 or manifest["prompt"]["context_tokens"] != 1024:
        raise SystemExit("workload shape mismatch")
    verify_run("cpu", manifest["runs"]["cpu"])
    verify_run("gpu", manifest["runs"]["gpu1"])
    source_evidence = Path("docs/history/evidence/2026-12-09-p2-13i-t5500-current-source-refresh")
    if sha256(source_evidence / "asm-llm-safe.bin") != manifest["binaries"]["cpu_sha256"]:
        raise SystemExit("CPU binary identity mismatch")
    if sha256(source_evidence / "asm-llm-gpu-volta.bin") != manifest["binaries"]["gpu_sha256"]:
        raise SystemExit("GPU binary identity mismatch")

    cpu = np.fromfile(ROOT / "cpu-logits.bin", dtype=np.float32)
    gpu = np.fromfile(ROOT / "gpu-logits.bin", dtype=np.float32)
    if (
        cpu.size != 151_936
        or gpu.size != cpu.size
        or not np.isfinite(cpu).all()
        or not np.isfinite(gpu).all()
    ):
        raise SystemExit("logits payload is missing, malformed, or non-finite")
    a = cpu.astype(np.float64)
    b = gpu.astype(np.float64)
    delta = a - b
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    max_abs = float(np.max(np.abs(delta)))
    rmse = float(np.sqrt(np.mean(delta * delta)))
    recorded = manifest["parity"]
    if (
        abs(cosine - recorded["cosine"]) > 1e-12
        or abs(max_abs - recorded["max_abs"]) > 1e-12
        or abs(rmse - recorded["rmse"]) > 1e-12
    ):
        raise SystemExit("recomputed logit parity does not match manifest")
    if cosine < 0.99999 or max_abs > 1e-3 or rmse > 1e-4:
        raise SystemExit("long-context CPU/GPU logit parity exceeds the bounded gate")

    rows = list(csv.reader((ROOT / "gpu-telemetry.csv").open(encoding="utf-8")))
    powers = [float(row[3].strip().split()[0]) for row in rows if len(row) >= 6]
    limits = [float(row[4].strip().split()[0]) for row in rows if len(row) >= 6]
    telemetry = manifest["gpu1_telemetry"]
    if (
        not powers
        or max(powers) != telemetry["max_power_w"]
        or any(limit != 150.0 for limit in limits)
    ):
        raise SystemExit("power telemetry or configured-limit record mismatch")
    if max(powers) <= 150.0 or not telemetry["sampled_power_exceeded_configured_limit"]:
        raise SystemExit("the recorded above-limit telemetry was lost")
    if (
        manifest["host"]["gpu0_visible_to_gpu_run"]
        or telemetry["settled_gpu1_memory_mib"] != 0
        or not telemetry["shared_lock_available_after"]
    ):
        raise SystemExit("GPU isolation or cleanup record mismatch")
    after = (ROOT / "post-cleanup-check.txt").read_text(encoding="utf-8")
    if (
        f"1, Tesla V100-SXM2-16GB, {EXPECTED_UUID}, 0 MiB, 0 %," not in after
        or "lock_available=yes" not in after
    ):
        raise SystemExit("GPU1 did not return to idle")
    print(
        "P2.13k evidence verified: context-1024 CPU/Volta outputs, logits, telemetry exceedance and cleanup"
    )


def test_p2_13k_long_context_evidence():
    """Pytest-collectable wrapper; skips when raw T5500 captures are absent."""
    try:
        main()
    except FileNotFoundError as exc:
        pytest.skip(f"raw evidence capture absent: {exc}")


if __name__ == "__main__":
    main()
