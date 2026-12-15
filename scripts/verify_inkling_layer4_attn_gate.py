#!/usr/bin/env python3
"""Validate the layer-4 gated-attention composition against scalar references."""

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
from gguf_q5_k import decode_q5_k
from verify_inkling_flash_attn import MODEL_SHA256, SOURCE_REVISION, parse_capture
from verify_inkling_layer4_qkv_projections import f64_projection, run_project

SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
STAGE_SHAPES = {
    "flash": (128, 24, 8, 1),
    "gate_input": (2304, 8, 1, 1),
    "gate_preact": (3072, 8, 1, 1),
    "gate_sigmoid": (3072, 8, 1, 1),
    "gated_attention": (3072, 8, 1, 1),
}
STAGE_METADATA_NODES = {
    "flash": "flash_node",
    "gate_input": "gate_input_node",
    "gate_preact": "gate_projection_node",
    "gate_sigmoid": "sigmoid_node",
    "gated_attention": "gated_node",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_content_sha256(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    digest = hashlib.sha256()
    with opener(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_gate_capture(
    path: Path,
    expected_format: str = "inkling-layer4-attn-gate-v1",
) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, object]] = {}
    current: dict[str, str] | None = None
    with opener(path, "rt", encoding="utf-8") as stream:
        if next(stream, "").rstrip("\n") != f"format\t{expected_format}":
            raise ValueError(f"unsupported capture format; expected {expected_format}")
        for line_number, line in enumerate(stream, 2):
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed gate capture at line {line_number}")
            if key == "stage":
                if current is not None:
                    stage_name = current["stage"]
                    if stage_name in stages:
                        raise ValueError(f"duplicate gate stage {stage_name}")
                    stages[stage_name] = _finish_stage(current, line_number)
                current = {"stage": value}
            elif (
                current is None
                or key.startswith("flash_callback_")
                or key
                in {
                    "gate_weight_name",
                    "gate_weight_type_id",
                    "gate_weight_type",
                    "gate_weight_shape",
                    "gate_weight_bytes",
                    "flash_node",
                    "flash_bias_source",
                    "gate_input_node",
                    "gate_projection_node",
                    "sigmoid_node",
                    "gated_node",
                    "output_weight_name",
                    "output_weight_type_id",
                    "output_weight_type",
                    "output_weight_shape",
                    "output_weight_bytes",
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
                    "query_weight",
                    "norm_weight",
                    "mix_state_prior_source_node",
                    "mix_state_current_source_node",
                    "scores_node",
                    "mix_node",
                    "probabilities_node",
                    "reshape_node",
                    "norm_node",
                    "score_callback_requests",
                    "score_callback_observations",
                    "probability_callback_requests",
                    "probability_callback_observations",
                    "mix_callback_requests",
                    "mix_callback_observations",
                    "reshape_callback_requests",
                    "reshape_callback_observations",
                    "norm_callback_requests",
                    "norm_callback_observations",
                    "norm_scaled_callback_requests",
                    "norm_scaled_callback_observations",
                    "state_norm_callback_requests",
                    "state_norm_callback_observations",
                    "norm_scaled_node",
                }
            ):
                if key in metadata:
                    raise ValueError(f"duplicate gate metadata {key}")
                metadata[key] = value
            else:
                if key in current:
                    raise ValueError(f"duplicate stage field {key}")
                current[key] = value
        if current is not None:
            stage_name = current["stage"]
            if stage_name in stages:
                raise ValueError(f"duplicate gate stage {stage_name}")
            stages[stage_name] = _finish_stage(current, line_number + 1)
    return metadata, stages


def _finish_stage(stage: dict[str, str], line_number: int) -> dict[str, object]:
    if set(stage) != {"stage", "node", "type", "shape", "values_hex"}:
        raise ValueError(f"tensor stage fields differ at line {line_number}")
    try:
        shape = tuple(int(dim) for dim in stage["shape"].split(","))
        values = np.fromiter(
            (float.fromhex(item) for item in stage["values_hex"].split(",")),
            dtype=np.float32,
        )
    except (KeyError, ValueError) as error:
        raise ValueError(f"invalid tensor stage at line {line_number}") from error
    if math.prod(shape) != values.size:
        raise ValueError(f"stage element count differs at line {line_number}")
    return {
        "node": stage["node"],
        "type": stage["type"],
        "shape": shape,
        "values": values.reshape(tuple(reversed(shape))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--flash-capture", type=Path, required=True)
    parser.add_argument("--flash-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--gate-weight", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sigmoid-atol", type=float, default=1e-7)
    args = parser.parse_args()

    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from the pinned Inkling artifact")
    source_hash = sha256_file(args.model_graph_source)
    if source_hash != SOURCE_FILE_SHA256:
        raise ValueError("pinned Inkling2 graph source differs")
    flash_hash = capture_content_sha256(args.flash_capture)
    flash_validation = json.loads(args.flash_validation.read_text(encoding="utf-8"))
    if (
        flash_validation.get("task") != "P1.426"
        or flash_validation.get("capture_sha256") != flash_hash
    ):
        raise ValueError("P1.426 dense-attention trace identity differs")

    metadata, stages = parse_gate_capture(args.capture)
    if set(stages) != set(STAGE_SHAPES):
        raise ValueError(f"gate stages differ: {sorted(stages)}")
    if metadata.get("source_revision") != SOURCE_REVISION or (
        metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
        or metadata.get("visit") != "0"
        or metadata.get("slot") != "0"
        or metadata.get("flash_callback_requests") != "48"
        or metadata.get("flash_callback_observations") != "48"
        or metadata.get("gate_weight_name") != "blk.4.attn_gate.weight"
    ):
        raise ValueError("layer-4 source, prompt, callback or gate-weight identity differs")
    gate_weight_shape = tuple(int(value) for value in metadata["gate_weight_shape"].split(","))
    if (
        gate_weight_shape != (2304, 3072, 1, 1)
        or gate_weight_shape[2:] != (1, 1)
        or int(metadata["gate_weight_type_id"]) < 0
        or int(metadata["gate_weight_bytes"]) <= 0
    ):
        raise ValueError("layer-4 gate weight format metadata is invalid")
    for name, expected_shape in STAGE_SHAPES.items():
        stage = stages[name]
        if stage["type"] != "f32" or stage["shape"] != expected_shape:
            raise ValueError(f"{name} type or shape differs: {stage['type']} {stage['shape']}")
        if stage["node"] != metadata.get(STAGE_METADATA_NODES[name]):
            raise ValueError(f"{name} graph node differs from capture metadata")
        if not np.isfinite(cast("np.ndarray", stage["values"])).all():
            raise ValueError(f"{name} contains a non-finite value")
    if not all(metadata.get(key) for key in STAGE_METADATA_NODES.values()):
        raise ValueError("layer-4 attention gate graph-node metadata is incomplete")

    flash_metadata, flash_visits = parse_capture(args.flash_capture)
    if (
        flash_metadata.get("format") != "inkling-layer4-flash-attn-capture-v1"
        or len(flash_visits) != 1
    ):
        raise ValueError("P1.426 capture does not contain one layer-4 attention visit")
    flash_record = cast("dict[str, object]", flash_visits[0]["tensors"]).get("output")
    if flash_record is None:
        raise ValueError("P1.426 layer-4 fused-attention output is missing")
    record = cast("dict[str, object]", flash_record)
    baseline_flash = cast("np.ndarray", record["values"]).reshape(
        tuple(reversed(cast("tuple[int, ...]", record["shape"])))
    )
    current_flash = cast("np.ndarray", stages["flash"]["values"])
    if not np.array_equal(current_flash, baseline_flash):
        raise ValueError("same-prompt layer-4 attention output differs from P1.426")

    preactivation = cast("np.ndarray", stages["gate_preact"]["values"]).reshape(8, 3072)
    gate_input = cast("np.ndarray", stages["gate_input"]["values"]).reshape(8, 2304)
    captured_sigmoid = cast("np.ndarray", stages["gate_sigmoid"]["values"]).reshape(8, 3072)
    flash = current_flash.reshape(8, 3072)
    captured_product = cast("np.ndarray", stages["gated_attention"]["values"]).reshape(8, 3072)
    expected_sigmoid = (1.0 / (1.0 + np.exp(-preactivation.astype(np.float64)))).astype(np.float32)
    sigmoid_error = np.abs(captured_sigmoid - expected_sigmoid)
    if float(np.max(sigmoid_error)) > args.sigmoid_atol:
        raise AssertionError(f"gate sigmoid error exceeds tolerance: {np.max(sigmoid_error)}")
    expected_product = flash * captured_sigmoid
    product_error = np.abs(captured_product - expected_product)
    product_max_error = float(np.max(product_error))
    if product_max_error != 0.0:
        raise AssertionError(
            f"gated attention product is not bitwise reproducible: {product_max_error}"
        )

    weight_payload = args.gate_weight.read_bytes()
    if len(weight_payload) != int(metadata["gate_weight_bytes"]):
        raise ValueError("captured Q5_K gate-weight payload size differs")
    decoded_weight = decode_q5_k(weight_payload, (3072, 2304))
    projection_errors: list[float] = []
    reference_errors: list[float] = []
    q8_hashes: list[str] = []
    for token in range(8):
        projected, packed = run_project(args.runner, 13, 3072, weight_payload, gate_input[token])
        expected_packed = quantize_q8_k(gate_input[token])
        if packed != expected_packed:
            raise ValueError(f"Q5_K gate projection Q8_K payload differs at token {token}")
        reference = f64_projection(decoded_weight, dequantize_q8_k(packed, 2304))
        reference_error = np.abs(projected.astype(np.float64) - reference)
        projection_error = np.abs(projected.astype(np.float64) - preactivation[token])
        if float(np.max(reference_error)) > 5e-3:
            raise AssertionError("Q5_K gate kernel differs from independent F64 reference")
        if float(np.max(projection_error)) > 5e-3:
            raise AssertionError("Q5_K gate kernel differs from captured preactivation")
        reference_errors.extend(reference_error.tolist())
        projection_errors.extend(projection_error.tolist())
        q8_hashes.append(hashlib.sha256(packed).hexdigest())

    result = {
        "task": "P1.427",
        "result": "PASS layer-4 gate sigmoid and gated-attention composition",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_hash,
        "capture_sha256": capture_content_sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "flash_reference_capture_sha256": flash_hash,
        "position_ids": list(range(8)),
        "visit": 0,
        "slot": 0,
        "graph_nodes": {
            key: metadata[key]
            for key in (
                "flash_node",
                "flash_bias_source",
                "gate_projection_node",
                "sigmoid_node",
                "gated_node",
            )
        },
        "flash_callback_requests": 48,
        "flash_callback_observations": 48,
        "gate_elements": int(captured_sigmoid.size),
        "gate_weight_metadata": {
            "name": metadata["gate_weight_name"],
            "type_id": int(metadata["gate_weight_type_id"]),
            "type": metadata["gate_weight_type"],
            "shape": list(gate_weight_shape),
            "bytes": int(metadata["gate_weight_bytes"]),
        },
        "sigmoid_max_absolute_error": float(np.max(sigmoid_error)),
        "sigmoid_absolute_tolerance": args.sigmoid_atol,
        "gated_product_max_absolute_error": product_max_error,
        "gated_product_bitwise_exact": True,
        "flash_matches_p1_426_bitwise": True,
        "gate_weight_payload_sha256": hashlib.sha256(weight_payload).hexdigest(),
        "quantized_gate_projection_oracle": True,
        "quantized_gate_projection_output_count": len(projection_errors),
        "quantized_gate_projection_max_absolute_error": max(projection_errors),
        "quantized_gate_projection_reference_max_absolute_error": max(reference_errors),
        "quantized_gate_projection_q8_k_sha256_by_token": q8_hashes,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "PASS P1.427; sigmoid max error "
        f"{result['sigmoid_max_absolute_error']:.6g}; gated product exact"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
