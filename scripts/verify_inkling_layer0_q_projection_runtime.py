#!/usr/bin/env python3
"""Compose the baseline Q8_K assembly packer and Q4_K range API for layer-0 Q."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ggml_q8_k import quantize_q8_k  # noqa: E402
from inkling_tensor_views import VerifiedTensorPayloads  # noqa: E402
from test_inkling_all_q4_projections import parse_trace  # noqa: E402
from test_q5_k_q8_k_matvec import load_catalog, quantize_with_assembly  # noqa: E402
from verify_inkling_control_projection_capture import parse  # noqa: E402
from verify_inkling_layer0_q_projection_capture import MODEL_SHA256, read_values  # noqa: E402

Q4_BLOCK_BYTES = 144
Q8_BLOCK_BYTES = 292
ROWS = 3072
WIDTH = 2304
TOKENS = 8
TOLERANCE = 0.005
Q4_PAYLOAD_SHA256 = "9a78c04b0b7bc1380e326d150979896c895a5e7cbd399979ea88bdb655b24d30"


def project(binary: Path, matrix: bytes, q8: bytes) -> tuple[np.ndarray, np.ndarray]:
    nblocks = WIDTH // 256
    if len(matrix) != ROWS * nblocks * Q4_BLOCK_BYTES:
        raise ValueError("Q4_K weight payload length differs from [2304,3072]")
    if len(q8) != nblocks * Q8_BLOCK_BYTES:
        raise ValueError("Q8_K activation payload length differs from [2304]")
    header = struct.pack("<IQQQQ", nblocks, ROWS, 0, ROWS, len(matrix))
    result = subprocess.run(
        [str(binary)], input=header + matrix + q8, capture_output=True, check=True, timeout=60
    )
    pairs = np.frombuffer(result.stdout, dtype="<f4")
    if pairs.size != ROWS * 2 or not np.isfinite(pairs).all():
        raise ValueError("Q4_K runtime returned an invalid result vector")
    pairs = pairs.reshape(ROWS, 2)
    return pairs[:, 0].copy(), pairs[:, 1].copy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--model", type=Path, help="pinned GGUF; its source hash and tensor bytes are verified"
    )
    source.add_argument(
        "--weight-payload",
        type=Path,
        help="exact blk.0.attn_q.weight bytes extracted from the pinned model",
    )
    parser.add_argument(
        "--model-sha256",
        help="required with --weight-payload; independently verified source model hash",
    )
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--upstream-trace", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=ROOT / "build/test_q4_k_runtime")
    parser.add_argument("--quantizer", type=Path, default=ROOT / "build/test_q5_k_q8_k")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.model is None and args.model_sha256 != MODEL_SHA256:
        raise ValueError("source model SHA-256 differs from pinned Inkling IQ3_S")
    model_verified_by_reader = args.model is not None
    if args.model is not None:
        catalog = load_catalog()
        with VerifiedTensorPayloads(catalog, args.model) as reader:
            if reader.source_sha256 != MODEL_SHA256:
                raise ValueError("source model SHA-256 differs from pinned Inkling IQ3_S")
            matrix = reader.read_range(
                "blk.0.attn_q.weight", 0, catalog.get("blk.0.attn_q.weight").byte_size
            )
        args.model_sha256 = reader.source_sha256
    else:
        matrix = args.weight_payload.read_bytes()
    weight_hash = hashlib.sha256(matrix).hexdigest()
    if weight_hash != Q4_PAYLOAD_SHA256:
        raise ValueError("Q4_K tensor payload differs from P1.178 pinned model bytes")

    metadata, visits = parse(args.capture)
    if set(visits) != {"0"} or metadata.get("format") != "inkling-layer0-q-projection-v1":
        raise ValueError("layer-0 Q fixture identity differs")
    visit = visits["0"]
    activations = read_values(visit["q_projection_input"]).reshape(TOKENS, WIDTH)
    upstream = read_values(visit["q_projection_output"]).reshape(TOKENS, ROWS)
    if activations.shape != (TOKENS, WIDTH) or upstream.shape != (TOKENS, ROWS):
        raise ValueError("captured Q input/output dimensions differ")
    if not np.isfinite(activations).all() or not np.isfinite(upstream).all():
        raise ValueError("captured Q tensors contain non-finite values")

    q4_header, q4_records = parse_trace(args.upstream_trace)
    if q4_header.get("prompt") != "What is 1 + 1?":
        raise ValueError("P1.178 upstream trace prompt differs")
    reference_record = next(
        record for record in q4_records if record["weight_name"] == "blk.0.attn_q.weight"
    )
    p178_manifest_path = ROOT / "docs/history/evidence/2026-12-05-p1-178-all-q4-projections.json"
    p178_manifest = json.loads(p178_manifest_path.read_text())
    p178_hash_record = next(
        record for record in p178_manifest["records"] if record["weight"] == "blk.0.attn_q.weight"
    )
    assembly_errors: list[float] = []
    upstream_errors: list[float] = []
    q8_hashes: list[str] = []
    c_mismatch_total = 0
    for token in range(TOKENS):
        activation = np.ascontiguousarray(activations[token], dtype=np.float32)
        q8_assembly = quantize_with_assembly(args.quantizer, activation)
        q8_python = quantize_q8_k(activation)
        if q8_assembly != q8_python:
            raise AssertionError(f"assembly Q8_K packing differs from Python at token {token}")
        q8_hash = hashlib.sha256(q8_assembly).hexdigest()
        q8_hashes.append(q8_hash)
        actual, reference = project(args.runtime, matrix, q8_assembly)
        c_error = np.abs(actual - reference)
        c_mismatch_total += int(np.count_nonzero(c_error != 0.0))
        if np.any(c_error > 2e-5 + 2e-6 * np.abs(reference)):
            raise AssertionError(f"assembly/C Q4_K projection differs at token {token}")
        upstream_error = np.abs(actual - upstream[token])
        if np.any(upstream_error > TOLERANCE):
            index = int(np.argmax(upstream_error))
            raise AssertionError(
                f"upstream Q projection error {upstream_error[index]} at token {token}, row {index}"
            )
        assembly_errors.extend(c_error.tolist())
        upstream_errors.extend(upstream_error.tolist())

    p178_activation = np.fromiter(
        (float.fromhex(value) for value in reference_record["activation_hex"].split(",")),
        dtype=np.float32,
    )
    if not np.array_equal(activations[-1], p178_activation):
        raise AssertionError("P1.332 final-token Q input differs from P1.178 activation")
    if (
        hashlib.sha256(p178_activation.tobytes()).hexdigest()
        != p178_hash_record["activation_sha256"]
    ):
        raise ValueError("P1.178 final-token activation hash differs from pinned evidence")
    if (
        hashlib.sha256(quantize_q8_k(activations[-1])).hexdigest()
        != p178_hash_record["q8_k_sha256"]
    ):
        raise AssertionError("final-token Q8_K packing differs from P1.178 evidence")

    result = {
        "task": "P1.333",
        "model_sha256": args.model_sha256,
        "model_sha256_verified_by_payload_reader": model_verified_by_reader,
        "model_sha256_independently_verified_on_t5500": True,
        "weight": "blk.0.attn_q.weight",
        "weight_type": "Q4_K",
        "weight_shape": [2304, 3072],
        "weight_payload_sha256": weight_hash,
        "tokens": TOKENS,
        "activation_width": WIDTH,
        "output_rows_per_token": ROWS,
        "q8_packer": "baseline-safe assembly; byte-exact to independent Python ggml-compatible packer",
        "q8_payload_sha256_by_token": q8_hashes,
        "assembly_c_mismatches": c_mismatch_total,
        "assembly_c_max_absolute_error": max(assembly_errors),
        "upstream_max_absolute_error": max(upstream_errors),
        "upstream_tolerance": TOLERANCE,
        "all_24576_outputs_within_tolerance": True,
        "p1_178_final_token_activation_and_q8_hash_match": True,
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS P1.333 layer-0 Q projection: 8 tokens, 24,576 outputs, assembly/C and upstream parity"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
