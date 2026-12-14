#!/usr/bin/env python3
"""Validate all captured layer-0 K outputs through the baseline Q5_K CPU API."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ggml_q8_k import quantize_q8_k  # noqa: E402
from test_inkling_all_q5_projections import parse_trace  # noqa: E402
from test_q5_k_q8_k_matvec import invoke, quantize_with_assembly  # noqa: E402
from verify_inkling_control_projection_capture import parse  # noqa: E402
from verify_inkling_layer0_q_projection_capture import MODEL_SHA256, read_values  # noqa: E402

ROWS = 1024
WIDTH = 2304
TOKENS = 8
Q5_BLOCK_BYTES = 176
Q8_BLOCK_BYTES = 292
WEIGHT_SHA256 = "d31e2abb8838e2cc34ad248fd05886667c488c244cab4512acc4aaaae6ae6639"
TOLERANCE = 0.005


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=ROOT / "build/test_q5_k_q8_k")
    parser.add_argument("--quantizer", type=Path, default=ROOT / "build/test_q5_k_q8_k")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    matrix = args.weight_payload.read_bytes()
    weight_hash = hashlib.sha256(matrix).hexdigest()
    if weight_hash != WEIGHT_SHA256 or len(matrix) != ROWS * (WIDTH // 256) * Q5_BLOCK_BYTES:
        raise ValueError("blk.0.attn_k.weight bytes differ from the pinned Q5_K tensor")
    metadata, visits = parse(args.capture)
    if metadata.get("format") != "inkling-layer0-k-projection-v1" or set(visits) != {"0"}:
        raise ValueError("pinned K capture identity differs")
    visit = visits["0"]
    activations = read_values(visit["k_projection_input"]).reshape(TOKENS, WIDTH)
    upstream = read_values(visit["k_projection_output"]).reshape(TOKENS, ROWS)
    if metadata.get("k_input_norm_weight") != "blk.0.attn_norm.weight":
        raise ValueError("K input does not follow the captured layer-0 SWA norm path")

    c_mismatches = 0
    c_max_error = 0.0
    upstream_max_error = 0.0
    q8_hashes: list[str] = []
    last_assembly: np.ndarray | None = None
    for token in range(TOKENS):
        activation = np.ascontiguousarray(activations[token], dtype=np.float32)
        q8_assembly = quantize_with_assembly(args.quantizer, activation)
        if q8_assembly != quantize_q8_k(activation):
            raise AssertionError(f"assembly Q8_K packer differs from Python at token {token}")
        q8_hashes.append(hashlib.sha256(q8_assembly).hexdigest())
        assembly, oracle = invoke(args.runtime, matrix, q8_assembly, WIDTH // 256, ROWS, 0, ROWS)
        c_error = np.abs(assembly - oracle)
        c_mismatches += int(np.count_nonzero(c_error != 0.0))
        if np.any(c_error > 2e-5 + 2e-6 * np.abs(oracle)):
            raise AssertionError(f"assembly/C Q5_K projection differs at token {token}")
        upstream_error = np.abs(assembly - upstream[token])
        if np.any(upstream_error > TOLERANCE):
            row = int(np.argmax(upstream_error))
            raise AssertionError(
                f"upstream K projection mismatch {upstream_error[row]} at token {token}, row {row}"
            )
        c_max_error = max(c_max_error, float(c_error.max()))
        upstream_max_error = max(upstream_max_error, float(upstream_error.max()))
        last_assembly = assembly

    p174 = json.loads(
        (ROOT / "docs/history/evidence/2026-12-05-p1-174-all-q5-projections.json").read_text()
    )
    p174_record = next(item for item in p174["records"] if item["weight"] == "blk.0.attn_k.weight")
    _, p174_trace_records = parse_trace(
        ROOT / "docs/history/evidence/2026-12-05-p1-174-upstream-all-q5-projections.tsv"
    )
    p174_trace = next(
        item for item in p174_trace_records if item["weight_name"] == "blk.0.attn_k.weight"
    )
    p174_activation = np.fromiter(
        (float.fromhex(value) for value in p174_trace["activation_hex"].split(",")),
        dtype=np.float32,
    )
    p174_output = np.fromiter(
        (float.fromhex(value) for value in p174_trace["projection_hex"].split(",")),
        dtype=np.float32,
    )
    last_activation_hash = hashlib.sha256(activations[-1].tobytes()).hexdigest()
    if last_activation_hash != p174_record["activation_sha256"] or not np.array_equal(
        activations[-1], p174_activation
    ):
        raise AssertionError("final-token K activation hash differs from P1.174")
    if q8_hashes[-1] != p174_record["q8_k_sha256"]:
        raise AssertionError("final-token K Q8_K hash differs from P1.174")
    p174_output_error = (
        np.abs(last_assembly - p174_output) if last_assembly is not None else np.array([np.inf])
    )
    if p174_output.size != ROWS or np.any(p174_output_error > TOLERANCE):
        raise AssertionError("final-token K projection differs from P1.174 upstream output")

    result = {
        "task": "P1.336",
        "model_sha256": MODEL_SHA256,
        "weight": "blk.0.attn_k.weight",
        "weight_type": "Q5_K",
        "weight_shape": [2304, 1024],
        "weight_payload_sha256": weight_hash,
        "normalization_weight": metadata["k_input_norm_weight"],
        "tokens": TOKENS,
        "outputs": TOKENS * ROWS,
        "q8_payload_sha256_by_token": q8_hashes,
        "assembly_c_mismatches": c_mismatches,
        "assembly_c_max_absolute_error": c_max_error,
        "upstream_max_absolute_error": upstream_max_error,
        "upstream_tolerance": TOLERANCE,
        "p1_174_final_token_activation_and_q8_hash_match": True,
        "p1_174_final_token_upstream_output_max_absolute_error": float(p174_output_error.max()),
        "all_outputs_within_tolerance": True,
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS P1.336 layer-0 K projection: {TOKENS} tokens, {TOKENS * ROWS} outputs, assembly/C and upstream parity"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
