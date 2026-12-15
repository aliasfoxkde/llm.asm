#!/usr/bin/env python3
"""Validate the layer-1 Q6_K output projection with an independent CPU oracle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import cast

import numpy as np
from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_q6_k import decode_q6_k
from verify_inkling_flash_attn import MODEL_SHA256, SOURCE_REVISION
from verify_inkling_layer1_attn_gate import parse_gate_capture

SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
GATE_CAPTURE_SHA256 = "a289dbc51201662f0eec8d39ac508ad686313750160d86d3e2b328cc8e080710"
WEIGHT_PAYLOAD_SHA256 = "07af79f6dc41fe1df5f28e5963129fc93c9fc4a2305d7029af47c27cacd6b08f"
EXPECTED_SHAPES = {
    "flash": (128, 24, 8, 1),
    "gate_input": (2304, 8, 1, 1),
    "gate_preact": (3072, 8, 1, 1),
    "gate_sigmoid": (3072, 8, 1, 1),
    "gated_attention": (3072, 8, 1, 1),
    "projection_input": (3072, 8, 1, 1),
    "projection_output": (2304, 8, 1, 1),
}
EXPECTED_NODES = {
    "flash": "node_232",
    "gate_input": "node_178",
    "gate_preact": "node_235",
    "gate_sigmoid": "node_236",
    "gated_attention": "node_237",
    "projection_input": "node_237",
    "projection_output": "node_238",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_capture_stages(
    path: Path, expected_format: str = "inkling-layer1-output-projection-v1"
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
    parser.add_argument("--weight-payload", type=Path, required=True)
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
    if gate_hash != GATE_CAPTURE_SHA256:
        raise ValueError("P1.382 layer-1 gate capture identity differs")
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
        if stage["node"] != EXPECTED_NODES[name]:
            raise ValueError(f"unexpected {name} graph node: {stage['node']}")
        if not np.isfinite(cast("np.ndarray", stage["values"])).all():
            raise ValueError(f"{name} contains non-finite values")
    expected_metadata = {
        "gate_weight_name": "blk.1.attn_gate.weight",
        "flash_node": "node_232",
        "flash_bias_source": "node_231",
        "gate_projection_node": "node_235",
        "sigmoid_node": "node_236",
        "gated_node": "node_237",
        "output_weight_name": "blk.1.attn_output.weight",
        "output_weight_type": "q6_K",
        "output_weight_shape": "3072,2304,1,1",
        "output_projection_node": "node_238",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("layer-1 weight binding or graph ancestry differs")

    gate_metadata, gate_stages = parse_gate_capture(args.gate_capture)
    if gate_metadata.get("gated_node") != "node_237":
        raise ValueError("P1.382 gated-attention graph identity differs")
    gate_product = gate_stages["gated_attention"]["values"].reshape(8, 3072)
    projection_input = stages["projection_input"]["values"].reshape(8, 3072)  # type: ignore[attr-defined]
    if not np.array_equal(gate_product, projection_input):
        raise AssertionError("projection input differs from P1.382 gated output")

    raw = args.weight_payload.read_bytes()
    expected_payload_bytes = 5_806_080
    if len(raw) != expected_payload_bytes:
        raise ValueError(f"Q6_K payload size differs: {len(raw)}")
    weight = decode_q6_k(raw, (2304, 3072)).astype(np.float64)
    activations = np.stack(
        [dequantize_q8_k(quantize_q8_k(row), 3072) for row in projection_input]
    ).astype(np.float64)
    expected = activations @ weight.T
    actual = stages["projection_output"]["values"].reshape(8, 2304).astype(np.float64)  # type: ignore[attr-defined]
    errors = np.abs(actual - expected)
    maximum_error = float(np.max(errors))
    if maximum_error > args.atol:
        raise AssertionError(
            f"Q6_KxQ8_K dense F64 projection error {maximum_error} exceeds {args.atol}"
        )

    payload_hash = hashlib.sha256(raw).hexdigest()
    if payload_hash != WEIGHT_PAYLOAD_SHA256:
        raise ValueError("layer-1 output projection payload hash differs")
    result = {
        "task": "P1.383",
        "result": "PASS same-run layer-1 Q6_K output projection",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_hash,
        "capture_sha256": sha256_file(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "gate_capture_sha256": gate_hash,
        "weight": "blk.1.attn_output.weight",
        "weight_type": "Q6_K (GGML type 14)",
        "weight_shape_gguf": [3072, 2304],
        "weight_payload_bytes": len(raw),
        "weight_payload_sha256": payload_hash,
        "projection_input_equals_p1_382_gated_output_bitwise": True,
        "projection_input_sha256": hashlib.sha256(
            projection_input.astype("<f4", copy=False).tobytes()
        ).hexdigest(),
        "q8_k_activation_sha256": hashlib.sha256(
            b"".join(quantize_q8_k(row) for row in projection_input)
        ).hexdigest(),
        "dense_q6_k_q8_k_max_absolute_error": maximum_error,
        "dense_q6_k_q8_k_mean_absolute_error": float(np.mean(errors)),
        "absolute_tolerance": args.atol,
        "projection_elements": int(actual.size),
        "cpu_only": True,
        "performance_claim": False,
        "full_runtime_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS P1.383; Q6_KxQ8_K max error {maximum_error:.7g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
