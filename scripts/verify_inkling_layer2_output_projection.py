#!/usr/bin/env python3
"""Validate the layer-2 Q5_K output projection with an independent CPU oracle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_q5_k import decode_q5_k
from verify_inkling_flash_attn import MODEL_SHA256, SOURCE_REVISION
from verify_inkling_layer2_attn_gate import parse_gate_capture

SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
WEIGHT_PAYLOAD_SHA256 = "b5f3e9fcc711dd5a48873f39dd52d7c6785b813ee2695d878690503716d58094"
EXPECTED_SHAPES = {
    "flash": (128, 24, 8, 1),
    "gate_input": (2304, 8, 1, 1),
    "gate_preact": (3072, 8, 1, 1),
    "gate_sigmoid": (3072, 8, 1, 1),
    "gated_attention": (3072, 8, 1, 1),
    "projection_input": (3072, 8, 1, 1),
    "projection_output": (2304, 8, 1, 1),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_assembly_project(
    runner: list[str], rows: int, width: int, weights: bytes, activation: np.ndarray
) -> tuple[np.ndarray, bytes]:
    header = struct.pack("<IIQ", rows, width, len(weights))
    payload = header + weights + np.asarray(activation, dtype="<f4").tobytes()
    completed = subprocess.run(runner, input=payload, capture_output=True, check=True, timeout=60)
    output_bytes = rows * 4
    q8_bytes = (width // 256) * 292
    if len(completed.stdout) != output_bytes + q8_bytes:
        raise ValueError("assembly Q5_K runner returned an invalid output length")
    output = np.frombuffer(completed.stdout[:output_bytes], dtype="<f4").copy()
    return output, completed.stdout[output_bytes:]


def parse_capture_stages(
    path: Path, expected_format: str = "inkling-layer2-output-projection-v1"
) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, object]] = {}
    current: dict[str, str] | None = None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        if next(stream, "").rstrip("\n") != f"format\t{expected_format}":
            raise ValueError(f"unsupported capture format; expected {expected_format}")
        for line_number, line in enumerate(stream, 2):
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed projection capture at line {line_number}")
            if key == "stage":
                if current is not None:
                    _finish_stage(stages, current, line_number)
                current = {"stage": value}
            elif current is None or key in {
                "flash_callback_requests",
                "flash_callback_observations",
                "gate_weight_name",
                "gate_input_node",
                "flash_node",
                "flash_bias_source",
                "gate_projection_node",
                "sigmoid_node",
                "gated_node",
                "output_weight_name",
                "output_weight_type",
                "output_weight_shape",
                "output_projection_node",
                "convolution_node",
                "convolution_weight_name",
                "convolution_weight_shape",
                "convolution_window_shape",
                "convolution_raw_shape",
                "residual_node",
                "attn_out_node",
                "attn_out_scale_hex",
                "residual_add_node",
                "block_input_node",
                "ffn_inp_node",
                "attn_out_callback_requests",
                "attn_out_callback_observations",
                "ffn_inp_callback_requests",
                "ffn_inp_callback_observations",
            }:
                if key in metadata:
                    raise ValueError(f"duplicate projection metadata {key}")
                metadata[key] = value
            else:
                if key in current:
                    raise ValueError(f"duplicate projection stage field {key}")
                current[key] = value
        if current is not None:
            _finish_stage(stages, current, line_number + 1)
    return metadata, stages


def _finish_stage(
    stages: dict[str, dict[str, object]], stage: dict[str, str], line_number: int
) -> None:
    if set(stage) != {"stage", "node", "type", "shape", "values_hex"}:
        raise ValueError(f"projection tensor fields differ at line {line_number}")
    name = stage["stage"]
    if name in stages:
        raise ValueError(f"duplicate projection tensor {name}")
    try:
        shape = tuple(int(dim) for dim in stage["shape"].split(","))
        values = np.fromiter(
            (float.fromhex(value) for value in stage["values_hex"].split(",")),
            dtype=np.float32,
        )
    except (KeyError, ValueError) as error:
        raise ValueError(f"invalid projection tensor {name}") from error
    if math.prod(shape) != values.size:
        raise ValueError(f"projection tensor element count differs for {name}")
    stages[name] = {
        "node": stage["node"],
        "type": stage["type"],
        "shape": shape,
        "values": values.reshape(tuple(reversed(shape))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--gate-capture", type=Path, required=True)
    parser.add_argument("--gate-validation", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--remote-runner", help="host:/absolute/path to a T5500 runner")
    parser.add_argument("--remote-runner-sha256")
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=5e-3)
    args = parser.parse_args()

    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from the pinned Inkling artifact")
    source_hash = sha256_file(args.model_graph_source)
    if source_hash != SOURCE_FILE_SHA256:
        raise ValueError("pinned Inkling2 graph source differs")
    gate_hash = sha256_file(args.gate_capture)
    gate_validation = json.loads(args.gate_validation.read_text(encoding="utf-8"))
    if (
        gate_validation.get("task") != "P1.396"
        or gate_validation.get("capture_sha256") != gate_hash
    ):
        raise ValueError("P1.396 layer-2 gate capture identity differs")
    metadata, stages = parse_capture_stages(args.capture)
    if set(stages) != set(EXPECTED_SHAPES):
        raise ValueError(f"projection stages differ: {sorted(stages)}")
    if metadata.get("source_revision") != SOURCE_REVISION or (
        metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
        or metadata.get("visit") != "0"
        or metadata.get("slot") != "0"
        or metadata.get("flash_callback_requests") != "48"
        or metadata.get("flash_callback_observations") != "48"
    ):
        raise ValueError("fixed-prompt or callback coverage differs")
    for name, expected_shape in EXPECTED_SHAPES.items():
        stage = stages[name]
        if stage["shape"] != expected_shape or stage["type"] != "f32":
            raise ValueError(f"unexpected {name} tensor contract")
        if not np.isfinite(cast("np.ndarray", stage["values"])).all():
            raise ValueError(f"{name} contains non-finite values")
    expected_metadata = {
        "gate_weight_name": "blk.2.attn_gate.weight",
        "output_weight_name": "blk.2.attn_output.weight",
        "output_weight_type": "q5_K",
        "output_weight_shape": "3072,2304,1,1",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("layer-2 weight binding or graph ancestry differs")

    gate_metadata, gate_stages = parse_gate_capture(args.gate_capture)
    if gate_metadata.get("gated_node") != gate_stages["gated_attention"]["node"]:
        raise ValueError("P1.396 gated-attention graph identity differs")
    if metadata.get("output_projection_node") != stages["projection_output"]["node"]:
        raise ValueError("output projection node metadata differs from captured stage")
    gate_product = gate_stages["gated_attention"]["values"].reshape(8, 3072)
    projection_input = stages["projection_input"]["values"].reshape(8, 3072)  # type: ignore[attr-defined]
    if not np.array_equal(gate_product, projection_input):
        raise AssertionError("projection input differs from P1.396 gated output")

    raw = args.weight_payload.read_bytes()
    expected_payload_bytes = 4_866_048
    if len(raw) != expected_payload_bytes:
        raise ValueError(f"Q5_K payload size differs: {len(raw)}")
    weight = decode_q5_k(raw, (2304, 3072)).astype(np.float64)
    activations = np.stack(
        [dequantize_q8_k(quantize_q8_k(row), 3072) for row in projection_input]
    ).astype(np.float64)
    expected = activations @ weight.T
    actual = stages["projection_output"]["values"].reshape(8, 2304).astype(np.float64)  # type: ignore[attr-defined]
    errors = np.abs(actual - expected)
    maximum_error = float(np.max(errors))
    if maximum_error > args.atol:
        raise AssertionError(
            f"Q5_KxQ8_K dense F64 projection error {maximum_error} exceeds {args.atol}"
        )

    payload_hash = hashlib.sha256(raw).hexdigest()
    if WEIGHT_PAYLOAD_SHA256 and payload_hash != WEIGHT_PAYLOAD_SHA256:
        raise ValueError("layer-2 output projection payload hash differs")
    assembly_outputs = []
    remote_outputs = []
    assembly_input_error = 0.0
    remote_input_error = 0.0
    if bool(args.remote_runner) != bool(args.remote_runner_sha256):
        raise ValueError("remote runner path and SHA-256 must be supplied together")
    remote_command = None
    if args.remote_runner:
        remote_host, separator, remote_path = args.remote_runner.partition(":")
        if not separator or not remote_host or not remote_path.startswith("/"):
            raise ValueError("remote runner must be host:/absolute/path")
        remote_command = ["ssh", remote_host, remote_path]
    for token in range(8):
        assembly, packed = run_assembly_project(
            [str(args.runner)],
            rows=2304,
            width=3072,
            weights=raw,
            activation=projection_input[token],
        )
        if packed != quantize_q8_k(projection_input[token]):
            raise ValueError("assembly Q8_K activation payload differs from Python")
        assembly_outputs.append(assembly)
        assembly_input_error = max(
            assembly_input_error,
            float(np.max(np.abs(assembly.astype(np.float64) - actual[token]))),
        )
        if remote_command:
            remote, remote_packed = run_assembly_project(
                remote_command,
                rows=2304,
                width=3072,
                weights=raw,
                activation=projection_input[token],
            )
            if remote_packed != packed:
                raise ValueError("T5500 Q8_K payload differs from the local assembly path")
            remote_outputs.append(remote)
            remote_input_error = max(
                remote_input_error,
                float(np.max(np.abs(remote.astype(np.float64) - actual[token]))),
            )
    assembly_outputs_array = np.stack(assembly_outputs).astype(np.float64)
    assembly_reference_error = float(np.max(np.abs(assembly_outputs_array - expected)))
    if assembly_input_error > args.atol or assembly_reference_error > args.atol:
        raise AssertionError("project Q5_K assembly output exceeds the dense reference tolerance")
    remote_reference_error = None
    remote_cross_host_error = None
    if remote_outputs:
        remote_array = np.stack(remote_outputs).astype(np.float64)
        remote_reference_error = float(np.max(np.abs(remote_array - expected)))
        remote_cross_host_error = float(np.max(np.abs(remote_array - assembly_outputs_array)))
        if remote_input_error > args.atol or remote_reference_error > args.atol:
            raise AssertionError("T5500 Q5_K assembly output exceeds the dense reference tolerance")
        if remote_cross_host_error != 0.0:
            raise AssertionError("T5500 and local assembly outputs differ")
    result = {
        "task": "P1.397",
        "result": "PASS same-run layer-2 Q5_K output projection",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_hash,
        "capture_sha256": sha256_file(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "gate_capture_sha256": gate_hash,
        "weight": "blk.2.attn_output.weight",
        "weight_type": "Q5_K (GGML type 13)",
        "weight_shape_gguf": [3072, 2304],
        "weight_payload_bytes": len(raw),
        "weight_payload_sha256": payload_hash,
        "projection_input_equals_p1_396_gated_output_bitwise": True,
        "projection_input_sha256": hashlib.sha256(
            projection_input.astype("<f4", copy=False).tobytes()
        ).hexdigest(),
        "q8_k_activation_sha256": hashlib.sha256(
            b"".join(quantize_q8_k(row) for row in projection_input)
        ).hexdigest(),
        "dense_q5_k_q8_k_max_absolute_error": maximum_error,
        "dense_q5_k_q8_k_mean_absolute_error": float(np.mean(errors)),
        "assembly_q5_k_q8_k_max_absolute_error": assembly_reference_error,
        "assembly_vs_upstream_max_absolute_error": assembly_input_error,
        "assembly_q8_k_payload_matches_python_bitwise": True,
        "remote_assembly_q5_k_q8_k_max_absolute_error": remote_reference_error,
        "remote_assembly_vs_upstream_max_absolute_error": remote_input_error,
        "remote_assembly_vs_local_max_absolute_error": remote_cross_host_error,
        "remote_runner_sha256": args.remote_runner_sha256,
        "absolute_tolerance": args.atol,
        "projection_elements": int(actual.size),
        "cpu_only": True,
        "performance_claim": False,
        "full_runtime_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS P1.397; Q5_KxQ8_K max error {maximum_error:.7g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
