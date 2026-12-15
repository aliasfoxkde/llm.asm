#!/usr/bin/env python3
"""Compare the baseline-safe assembly Q8_K packer with C and Python references."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from ggml_q8_k import BLOCK_BYTES, quantize_q8_k

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_inkling_q5_k_model_projection import parse_capture  # noqa: E402

EVIDENCE = ROOT / "docs/history/evidence"
ACTIVATION_SHA256 = "172bee0b41909a65c7acfb9184126d88617d5d9ea9616eeebfc9d2df5d037335"
EXPECTED_Q8_SHA256 = "b55e04125f2c71535b4c2c8864e0cb3d45f5583f01e36a07d2a87bb8ca2ba1ae"
QK_K = 256


def run(binary: Path, activation: np.ndarray) -> tuple[bytes, bytes]:
    if activation.size == 0 or activation.size % QK_K:
        raise ValueError("activation must contain complete Q8_K blocks")
    nblocks = activation.size // QK_K
    payload = struct.pack("<I", nblocks) + np.asarray(activation, dtype="<f4").tobytes()
    completed = subprocess.run(
        [str(binary), "--quantize"], input=payload, capture_output=True, timeout=20
    )
    if completed.returncode:
        raise RuntimeError(
            f"quantizer harness exited {completed.returncode}: "
            f"{completed.stderr.decode(errors='replace')}"
        )
    one_size = nblocks * BLOCK_BYTES
    if len(completed.stdout) != one_size * 2:
        raise AssertionError("quantizer harness returned an invalid packed block vector")
    return completed.stdout[:one_size], completed.stdout[one_size:]


def synthetic_tests(binary: Path) -> dict:
    rng = np.random.default_rng(0x51384B)
    vectors = []
    vectors.append(np.zeros(QK_K, dtype=np.float32))

    ties = np.zeros(QK_K, dtype=np.float32)
    ties[0] = 1.0
    ties[1:5] = np.asarray([-0.5, -1.5, -2.5, 0.5], dtype=np.float32) / np.float32(127.0)
    ties[5:7] = [-1.0, 1.0]
    vectors.append(ties)

    vectors.append(rng.normal(0.0, 1.25, 9 * QK_K).astype(np.float32))
    max_codes = max_bytes = 0
    for vector in vectors:
        asm, c_ref = run(binary, vector)
        py_ref = quantize_q8_k(vector)
        if asm != c_ref or asm != py_ref:
            raise AssertionError("assembly, C and Python Q8_K packed bytes differ")
        max_bytes = max(max_bytes, len(asm))
        codes = np.frombuffer(asm, dtype=np.int8, offset=4, count=256)
        max_codes = max(max_codes, int(np.max(np.abs(codes))))
    tie_packed, _ = run(binary, ties)
    tie_codes = np.frombuffer(tie_packed, dtype=np.int8, offset=4, count=256)
    if tuple(int(x) for x in tie_codes[1:5]) != (0, 2, 2, 0):
        raise AssertionError(
            f"nearest-even halfway codes differ: {tuple(int(x) for x in tie_codes[1:5])}"
        )

    invalid = subprocess.run([str(binary), "--invalid-quantize"], capture_output=True, timeout=5)
    if invalid.returncode:
        raise AssertionError("invalid quantizer ABI cases failed")
    nonfinite = np.zeros(QK_K, dtype=np.float32)
    nonfinite[17] = np.nan
    payload = struct.pack("<I", 1) + nonfinite.astype("<f4").tobytes()
    rejected = subprocess.run(
        [str(binary), "--quantize"], input=payload, capture_output=True, timeout=5
    )
    if rejected.returncode == 0:
        raise AssertionError("non-finite activation was accepted")
    return {
        "vectors": ["all zero", "positive/negative extrema and ties", "nine random blocks"],
        "assembly_c_python_packed_bytes_equal": True,
        "nearest_even_tie_codes": [int(x) for x in tie_codes[1:5]],
        "max_abs_code": max_codes,
        "max_test_packed_bytes": max_bytes,
        "invalid_dimensions_and_nonfinite_inputs": "rejected",
    }


def model_activation_test(binary: Path) -> dict:
    capture = EVIDENCE / "2026-12-05-p1-165-head-activation.tsv"
    activation, _, metadata = parse_capture(capture)
    activation_sha = hashlib.sha256(activation.tobytes()).hexdigest()
    if activation_sha != ACTIVATION_SHA256:
        raise ValueError("model-derived activation SHA256 differs from P1.165 evidence")
    assembly, c_reference = run(binary, activation)
    python_reference = quantize_q8_k(activation)
    if assembly != c_reference or assembly != python_reference:
        raise AssertionError("model-derived activation Q8_K bytes differ across implementations")
    packed_sha = hashlib.sha256(assembly).hexdigest()
    if packed_sha != EXPECTED_Q8_SHA256:
        raise AssertionError("model-derived Q8_K block digest differs from P1.168/P1.169 evidence")
    return {
        "activation_sha256": activation_sha,
        "activation_values": int(activation.size),
        "capture_layer": int(metadata["capture_layer_id"]),
        "q8_k_block_count": activation.size // QK_K,
        "q8_k_packed_bytes": len(assembly),
        "q8_k_packed_sha256": packed_sha,
        "assembly_c_python_packed_bytes_equal": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/test_q5_k_q8_k")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = {
        "synthetic": synthetic_tests(args.bin),
        "model_activation": model_activation_test(args.bin),
        "cpu_isa": "baseline x86-64 SSE2 only",
        "performance_claim": False,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS Q8_K assembly quantizer: synthetic vectors and model activation match C/Python; "
        f"model packed SHA256 {result['model_activation']['q8_k_packed_sha256']}"  # type: ignore[index]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
