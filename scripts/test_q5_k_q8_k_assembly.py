#!/usr/bin/env python3
"""Exercise the baseline-safe assembly Q5_K x Q8_K scalar row operator."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from ggml_q8_k import BLOCK_BYTES as Q8_K_BLOCK_BYTES
from ggml_q8_k import dequantize_q8_k, quantize_q8_k

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gguf_q5_k import BLOCK_BYTES as Q5_K_BLOCK_BYTES  # noqa: E402
from gguf_q5_k import QK_K  # noqa: E402
from inkling_tensor_views import VerifiedTensorPayloads  # noqa: E402
from verify_inkling_q5_k_full_projection import load_catalog, quantize_q8_k_activation  # noqa: E402
from verify_inkling_q5_k_model_projection import parse_capture  # noqa: E402

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
EVIDENCE = ROOT / "docs/history/evidence"
ROW_BYTES = 9 * Q5_K_BLOCK_BYTES


def run_harness(binary: Path, q5_row: bytes, q8_blocks: bytes) -> tuple[np.float32, np.float32]:
    if len(q5_row) == 0 or len(q5_row) % Q5_K_BLOCK_BYTES:
        raise ValueError("Q5_K row must contain complete blocks")
    nblocks = len(q5_row) // Q5_K_BLOCK_BYTES
    if len(q8_blocks) != nblocks * Q8_K_BLOCK_BYTES:
        raise ValueError("Q8_K block count must match Q5_K row")
    payload = struct.pack("<I", nblocks) + q5_row + q8_blocks
    result = subprocess.run([str(binary)], input=payload, capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(
            f"assembly harness exited {result.returncode}: {result.stderr.decode(errors='replace')}"
        )
    if len(result.stdout) != 2 * np.dtype("<f4").itemsize:
        raise AssertionError("assembly harness returned a malformed result")
    assembly, reference = np.frombuffer(result.stdout, dtype="<f4")
    return np.float32(assembly), np.float32(reference)


def synthetic_rows(binary: Path) -> float:
    rng = np.random.default_rng(0x515138)
    max_error = 0.0
    for nblocks in (1, 2, 9):
        q5 = bytearray(rng.integers(0, 256, nblocks * Q5_K_BLOCK_BYTES, dtype=np.uint8).tobytes())
        for block in range(nblocks):
            offset = block * Q5_K_BLOCK_BYTES
            q5[offset : offset + 4] = struct.pack(
                "<ee", 0.75 + block * 0.0625, 0.125 + block * 0.03125
            )
        activation = rng.normal(0.0, 0.75, nblocks * QK_K).astype(np.float32)
        q8 = quantize_q8_k(activation)
        actual, reference = run_harness(binary, bytes(q5), q8)
        error = float(abs(actual - reference))
        max_error = max(max_error, error)
        if error > 2e-4 + 2e-6 * abs(float(reference)):
            raise AssertionError(
                f"synthetic nblocks={nblocks}: asm={actual} C={reference} error={error}"
            )
    invalid = subprocess.run([str(binary), "--invalid"], capture_output=True, timeout=5)
    if invalid.returncode:
        raise AssertionError(f"invalid ABI cases failed with exit {invalid.returncode}")
    return max_error


def actual_model_row(binary: Path, model: Path) -> dict:
    activation, _, _ = parse_capture(EVIDENCE / "2026-12-05-p1-165-head-activation.tsv")
    if (
        hashlib.sha256(activation.tobytes()).hexdigest()
        != "172bee0b41909a65c7acfb9184126d88617d5d9ea9616eeebfc9d2df5d037335"
    ):
        raise ValueError("captured final activation hash differs from P1.165 evidence")
    q8 = quantize_q8_k(activation)
    dequantized = dequantize_q8_k(q8, activation.size)
    projection_activation = quantize_q8_k_activation(activation)
    if not np.array_equal(dequantized, projection_activation):
        raise ValueError("Q8_K block packer differs from the P1.166 projection activation")
    catalog = load_catalog()
    with VerifiedTensorPayloads(catalog, model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("source model SHA256 differs from the pinned IQ3_S asset")
        q5_row = reader.read_range("output.weight", 0, ROW_BYTES)
    row_evidence = json.loads(
        (EVIDENCE / "2026-12-05-p1-165-model-row-projection.json").read_text()
    )
    row_sha256 = hashlib.sha256(q5_row).hexdigest()
    if row_sha256 != row_evidence["row_payload_sha256"]:
        raise ValueError("actual output.weight row differs from P1.165 row evidence")
    assembly, reference = run_harness(binary, q5_row, q8)
    row_error = float(abs(assembly - reference))
    logits_path = EVIDENCE / "2026-12-05-p1-166-upstream-logits.f32"
    logits_manifest = json.loads((EVIDENCE / "2026-12-05-p1-166-full-projection.json").read_text())
    if (
        hashlib.sha256(logits_path.read_bytes()).hexdigest()
        != logits_manifest["upstream_logits_sha256"]
    ):
        raise ValueError("full upstream logits artifact differs from P1.166 evidence")
    upstream_logits = np.fromfile(logits_path, dtype="<f4")
    upstream_logit = float(upstream_logits[0])
    softcapped = np.float32(30.0 * np.tanh(np.float32(assembly / np.float32(30.0))))
    logit_error = float(abs(float(softcapped) - upstream_logit))
    if row_error > 2e-4 + 2e-6 * abs(float(reference)):
        raise AssertionError(f"actual row assembly/C error {row_error} exceeds tolerance")
    if logit_error > 0.005:
        raise AssertionError(f"actual row softcapped logit error {logit_error} exceeds 0.005")
    return {
        "source_sha256": MODEL_SHA256,
        "tensor": "output.weight",
        "row_index": 0,
        "row_bytes": len(q5_row),
        "row_sha256": row_sha256,
        "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
        "q8_k_activation_sha256": hashlib.sha256(q8).hexdigest(),
        "q8_k_dequantized_activation_matches_p1_166": True,
        "assembly_projection": float(assembly),
        "c_reference_projection": float(reference),
        "assembly_c_absolute_error": row_error,
        "upstream_token0_logit": upstream_logit,
        "softcapped_assembly_logit": float(softcapped),
        "upstream_softcapped_absolute_error": logit_error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/test_q5_k_q8_k")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    synthetic_error = synthetic_rows(args.bin)
    result = {
        "synthetic_cases": [1, 2, 9],
        "synthetic_max_assembly_c_error": synthetic_error,
        "invalid_abi_cases": "passed",
        "cpu_isa": "baseline x86-64 SSE2 only",
        "performance_claim": False,
    }
    if args.model:
        result["actual_model_row"] = actual_model_row(args.bin, args.model)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS Q5_K x Q8_K scalar row: synthetic max assembly/C error {synthetic_error:.7g}")
    if "actual_model_row" in result:
        actual = result["actual_model_row"]
        print(
            f"PASS actual output.weight row 0: assembly/C error {actual['assembly_c_absolute_error']:.7g}; "  # type: ignore[index]
            f"softcapped upstream logit error {actual['upstream_softcapped_absolute_error']:.7g}"  # type: ignore[index]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
