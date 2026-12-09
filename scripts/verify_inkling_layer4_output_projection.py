#!/usr/bin/env python3
"""Validate layer-4 attention output projection against project and dense CPU paths."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_q4_k import decode_q4_k
from gguf_q5_k import decode_q5_k
from gguf_q6_k import decode_q6_k
from verify_inkling_flash_attn import MODEL_SHA256, SOURCE_REVISION
from verify_inkling_layer4_attn_gate import parse_gate_capture

SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
FORMATS = {
    12: ("q4_K", 144, decode_q4_k),
    13: ("q5_K", 176, decode_q5_k),
    14: ("q6_K", 210, decode_q6_k),
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_sha256(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    digest = hashlib.sha256()
    with opener(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_project(runner: list[str], type_id: int, rows: int, width: int,
                weights: bytes, activation: np.ndarray) -> tuple[np.ndarray, bytes]:
    payload = (struct.pack("<IIQ", rows, width, len(weights)) + weights +
               np.asarray(activation, dtype="<f4").tobytes())
    completed = subprocess.run([*runner, str(type_id)], input=payload,
                               capture_output=True, check=True, timeout=60)
    output_bytes = rows * 4
    q8_bytes = (width // 256) * 292
    if len(completed.stdout) != output_bytes + q8_bytes:
        raise ValueError("project projection runner returned an invalid output length")
    output = np.frombuffer(completed.stdout[:output_bytes], dtype="<f4").copy()
    packed = completed.stdout[output_bytes:]
    if not np.isfinite(output).all():
        raise ValueError("project projection runner returned non-finite output")
    return output, packed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--gate-capture", type=Path, required=True)
    parser.add_argument("--gate-validation", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--remote-runner")
    parser.add_argument("--remote-runner-sha256")
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--atol", type=float, default=5e-3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from the pinned artifact")
    if file_sha256(args.model_graph_source) != SOURCE_FILE_SHA256:
        raise ValueError("pinned model graph source differs")
    if len(args.capture_source_sha256) != 64 or len(args.capture_binary_sha256) != 64:
        raise ValueError("capture source and binary hashes are required")
    if bool(args.remote_runner) != bool(args.remote_runner_sha256):
        raise ValueError("remote runner path and SHA-256 must be supplied together")
    remote_command: list[str] | None = None
    if args.remote_runner:
        host, separator, remote_path = args.remote_runner.partition(":")
        if not separator or not host or not remote_path.startswith("/"):
            raise ValueError("remote runner must be host:/absolute/path")
        remote_command = ["ssh", host, remote_path]

    gate_validation = json.loads(args.gate_validation.read_text(encoding="utf-8"))
    if (gate_validation.get("task") != "P1.427" or
            gate_validation.get("capture_sha256") != content_sha256(args.gate_capture)):
        raise ValueError("P1.427 gate capture identity differs")
    gate_meta, gate_stages = parse_gate_capture(args.gate_capture)
    if gate_meta.get("source_revision") != SOURCE_REVISION:
        raise ValueError("P1.427 source revision differs")
    metadata, stages = parse_gate_capture(
        args.capture, "inkling-layer4-output-projection-v1")
    expected_shapes = {
        "flash": (128, 24, 8, 1),
        "gate_input": (2304, 8, 1, 1),
        "gate_preact": (3072, 8, 1, 1),
        "gate_sigmoid": (3072, 8, 1, 1),
        "gated_attention": (3072, 8, 1, 1),
        "projection_input": (3072, 8, 1, 1),
        "projection_output": (2304, 8, 1, 1),
    }
    if set(stages) != set(expected_shapes):
        raise ValueError("layer-4 output projection stage set differs")
    for name, shape in expected_shapes.items():
        stage = stages[name]
        if stage["type"] != "f32" or stage["shape"] != shape:
            raise ValueError(f"{name} tensor contract differs")
        if not np.isfinite(stage["values"]).all():
            raise ValueError(f"{name} contains non-finite values")
    if (metadata.get("source_revision") != SOURCE_REVISION or
            metadata.get("prompt_token_count") != "8" or
            metadata.get("position_ids") != "0,1,2,3,4,5,6,7" or
            metadata.get("visit") != "0" or metadata.get("slot") != "0" or
            metadata.get("flash_callback_requests") != "48" or
            metadata.get("flash_callback_observations") != "48" or
            metadata.get("output_weight_name") != "blk.4.attn_output.weight" or
            metadata.get("output_projection_node") != stages["projection_output"]["node"]):
        raise ValueError("layer-4 output projection graph/model identity differs")
    shape = tuple(int(value) for value in metadata["output_weight_shape"].split(","))
    type_id = int(metadata["output_weight_type_id"])
    if shape != (3072, 2304, 1, 1) or type_id not in FORMATS:
        raise ValueError("active output projection tensor shape or type is unsupported")
    type_name, block_bytes, decoder = FORMATS[type_id]
    if metadata.get("output_weight_type") != type_name:
        raise ValueError("active output projection type name differs from type id")
    raw = args.weight_payload.read_bytes()
    rows, width = 2304, 3072
    expected_bytes = rows * (width // 256) * block_bytes
    if len(raw) != expected_bytes or len(raw) != int(metadata["output_weight_bytes"]):
        raise ValueError("output weight payload size differs from active tensor metadata")

    gate_product = gate_stages["gated_attention"]["values"].reshape(8, width)
    projection_input = stages["projection_input"]["values"].reshape(8, width)
    if not np.array_equal(gate_product, projection_input):
        raise AssertionError("projection input differs from P1.427 gated output")
    decoded = decoder(raw, (rows, width)).astype(np.float64)
    captured = stages["projection_output"]["values"].reshape(8, rows).astype(np.float64)
    reference_errors: list[np.ndarray] = []
    capture_errors: list[np.ndarray] = []
    remote_reference_errors: list[np.ndarray] = []
    remote_capture_errors: list[np.ndarray] = []
    remote_cross_errors: list[np.ndarray] = []
    q8_hashes: list[str] = []
    for token in range(8):
        assembly, packed = run_project([str(args.runner)], type_id, rows, width, raw,
                                       projection_input[token])
        expected_packed = quantize_q8_k(projection_input[token])
        if packed != expected_packed:
            raise ValueError(f"project Q8_K payload differs for token {token}")
        reference = (decoded @ dequantize_q8_k(packed, width).astype(np.float64))
        ref_error = np.abs(assembly.astype(np.float64) - reference)
        cap_error = np.abs(assembly.astype(np.float64) - captured[token])
        if float(np.max(ref_error)) > args.atol or float(np.max(cap_error)) > args.atol:
            raise AssertionError("project attention output projection exceeds tolerance")
        reference_errors.append(ref_error)
        capture_errors.append(cap_error)
        q8_hashes.append(hashlib.sha256(packed).hexdigest())
        if remote_command:
            remote, remote_packed = run_project(remote_command, type_id, rows,
                                                width, raw, projection_input[token])
            if remote_packed != packed:
                raise ValueError(f"T5500 Q8_K payload differs for token {token}")
            remote_ref_error = np.abs(remote.astype(np.float64) - reference)
            remote_cap_error = np.abs(remote.astype(np.float64) - captured[token])
            remote_diff = np.abs(remote.astype(np.float64) - assembly)
            if (float(np.max(remote_ref_error)) > args.atol or
                    float(np.max(remote_cap_error)) > args.atol or
                    float(np.max(remote_diff)) != 0.0):
                raise AssertionError("T5500 output differs from local project path or reference")
            remote_reference_errors.append(remote_ref_error)
            remote_capture_errors.append(remote_cap_error)
            remote_cross_errors.append(remote_diff)

    result = {
        "task": "P1.428",
        "result": "PASS layer-4 attention output projection",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": SOURCE_FILE_SHA256,
        "capture_sha256": content_sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "gate_capture_sha256": content_sha256(args.gate_capture),
        "weight": metadata["output_weight_name"],
        "weight_type": type_name,
        "weight_type_id": type_id,
        "weight_shape_gguf": list(shape[:2]),
        "weight_payload_bytes": len(raw),
        "weight_payload_sha256": hashlib.sha256(raw).hexdigest(),
        "projection_input_equals_p1_427_gated_output_bitwise": True,
        "project_reference_max_absolute_error": float(max(np.max(x) for x in reference_errors)),
        "project_capture_max_absolute_error": float(max(np.max(x) for x in capture_errors)),
        "project_q8_k_payload_sha256_by_token": q8_hashes,
        "remote_project_reference_max_absolute_error": (
            float(max(np.max(x) for x in remote_reference_errors))
            if remote_reference_errors else None
        ),
        "remote_project_capture_max_absolute_error": (
            float(max(np.max(x) for x in remote_capture_errors))
            if remote_capture_errors else None
        ),
        "remote_project_vs_local_max_absolute_error": (
            float(max(np.max(x) for x in remote_cross_errors))
            if remote_cross_errors else None
        ),
        "remote_runner_sha256": args.remote_runner_sha256,
        "projection_elements": rows * 8,
        "absolute_tolerance": args.atol,
        "cpu_only": True,
        "performance_claim": False,
        "full_runtime_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS P1.428; {type_name}×Q8_K project and independent reference match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
