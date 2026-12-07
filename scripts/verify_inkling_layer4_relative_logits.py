#!/usr/bin/env python3
"""Validate layer-4 Q/R clipping and relative table-minus-sink inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
SOURCE_FRAGMENTS = (
    "Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);",
    "Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);",
    "ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);",
    "ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);",
    "ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);",
    "table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens));",
    "return ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);",
)
STAGE_SHAPES = {
    "layer4_q_projection_input": (2304, 8, 1, 1),
    "layer4_q_projection_output": (3072, 8, 1, 1),
    "layer4_q_clip_weight": (128, 24, 1, 1),
    "layer4_qcur": (128, 24, 8, 1),
    "layer4_r_projection_input": (2304, 8, 1, 1),
    "layer4_r_projection_output": (384, 8, 1, 1),
    "layer4_r_clip_weight": (16, 24, 1, 1),
    "layer4_rcur": (16, 24, 8, 1),
    "layer4_relative_bias_weight": (16, 1024, 1, 1),
    "layer4_relative_table": (1025, 24, 8, 1),
    "layer4_sink_projection_input": (2304, 8, 1, 1),
    "layer4_sink_projection_output": (24, 8, 1, 1),
    "layer4_table_minus_sink": (1025, 24, 8, 1),
}
TRAILING_METADATA_KEYS = {
    "q_weight_type_id",
    "q_weight_type",
    "q_weight_shape",
    "q_weight_bytes",
    "r_weight_type_id",
    "r_weight_type",
    "r_weight_shape",
    "r_weight_bytes",
    "sink_weight_type_id",
    "sink_weight_type",
    "sink_weight_shape",
    "sink_weight_bytes",
    "relative_bias_weight_type_id",
    "relative_bias_weight_type",
    "relative_bias_weight_shape",
    "relative_bias_weight_bytes",
    "r_weight_payload_file",
    "sink_weight_payload_file",
    "q_weight_name",
    "r_weight_name",
    "sink_weight_name",
    "q_clip_weight_name",
    "r_clip_weight_name",
    "relative_bias_weight_name",
    "projection_inputs_shared",
    "q_clip_op",
    "r_clip_op",
    "q_l2_norm_epsilon_hex",
    "q_clip_scale_hex",
    "r_l2_norm_epsilon_hex",
    "r_clip_scale_hex",
    "table_op",
    "table_sink_op",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_content_sha256(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    digest = hashlib.sha256()
    with opener(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_capture(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, str]] = {}
    with opener(path, "rt", encoding="utf-8") as source:
        lines = source.read().splitlines()
    index = 0
    while index < len(lines):
        key, separator, value = lines[index].partition("\t")
        if key == "stage":
            fields: dict[str, str] = {}
            index += 1
            while index < len(lines) and not lines[index].startswith("stage\t"):
                field, field_separator, content = lines[index].partition("\t")
                if not field_separator:
                    raise ValueError(f"malformed stage field {field!r}")
                fields[field] = content
                index += 1
            for field in TRAILING_METADATA_KEYS:
                if field in fields:
                    metadata[field] = fields.pop(field)
            if value in stages:
                raise ValueError(f"duplicate stage {value}")
            stages[value] = fields
            continue
        if separator and value:
            metadata[key] = value
        index += 1
    return metadata, stages


def parse_stage(name: str, fields: dict[str, str]) -> list[float]:
    shape = tuple(int(value) for value in fields["shape"].split(","))
    if shape != STAGE_SHAPES[name] or fields.get("type") != "f32":
        raise ValueError(f"{name} tensor type or shape differs: {shape}")
    values = [float.fromhex(value) for value in fields["values_hex"].split(",")]
    if len(values) != math.prod(shape) or not all(map(math.isfinite, values)):
        raise ValueError(f"{name} element count or finite-value check failed")
    return values


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def validate_clip(
    projection: list[float],
    weights: list[float],
    actual: list[float],
    channels: int,
    heads: int,
    tokens: int,
    epsilon: float,
    scale: float,
) -> float:
    error = 0.0
    for token in range(tokens):
        for head in range(heads):
            offset = token * channels * heads + head * channels
            weight_offset = head * channels
            scaled = [
                f32(projection[offset + channel] * weights[weight_offset + channel])
                for channel in range(channels)
            ]
            sum_squares = 0.0
            for value in scaled:
                sum_squares += f32(value * value)
            norm = f32(math.sqrt(sum_squares))
            inverse = f32(1.0 / max(norm, epsilon))
            for channel, value in enumerate(scaled):
                expected = f32(f32(value * inverse) * scale)
                error = max(error, abs(actual[offset + channel] - expected))
    return error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--bridge-capture", type=Path, required=True)
    parser.add_argument("--bridge-validation", type=Path, required=True)
    parser.add_argument("--qkv-capture", type=Path, required=True)
    parser.add_argument("--qkv-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from the pinned Inkling fixture")
    source_hash = sha256(args.model_graph_source)
    if source_hash != MODEL_SOURCE_SHA256:
        raise ValueError("pinned Inkling graph source identity differs")
    source = args.model_graph_source.read_text(encoding="utf-8")
    if any(fragment not in source for fragment in SOURCE_FRAGMENTS):
        raise ValueError("pinned source no longer defines the Q/R relative-logit path")

    metadata, stage_fields = read_capture(args.capture)
    expected_metadata = {
        "format": "inkling-layer4-relative-logits-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "q_weight_name": "blk.4.attn_q.weight",
        "r_weight_name": "blk.4.attn_rel.weight",
        "sink_weight_name": "blk.4.attn_sink_proj.weight",
        "q_clip_weight_name": "blk.4.attn_q_clip.weight",
        "r_clip_weight_name": "blk.4.attn_rel_clip.weight",
        "relative_bias_weight_name": "blk.4.attn_rel_bias.weight",
        "projection_inputs_shared": "true",
        "q_clip_op": "SCALE",
        "r_clip_op": "SCALE",
        "table_op": "MUL_MAT",
        "table_sink_op": "SUB",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("capture prompt, source mapping or operator metadata differs")
    weight_metadata = {}
    for key, expected_shape in {
        "q": (2304, 3072, 1, 1),
        "r": (2304, 384, 1, 1),
        "sink": (2304, 24, 1, 1),
        "relative_bias": (16, 1024, 1, 1),
    }.items():
        weight_type = metadata.get(f"{key}_weight_type")
        weight_type_id = metadata.get(f"{key}_weight_type_id")
        weight_shape = tuple(
            int(value)
            for value in metadata.get(f"{key}_weight_shape", "").split(",")
        )
        weight_bytes = int(metadata.get(f"{key}_weight_bytes", "0"))
        if (not weight_type or weight_type_id is None or
                weight_shape != expected_shape or weight_bytes <= 0):
            raise ValueError(f"layer-4 {key} weight identity or layout is invalid")
        weight_metadata[key] = {
            "type_id": int(weight_type_id),
            "type": weight_type,
            "shape": list(weight_shape),
            "bytes": weight_bytes,
        }
    if set(stage_fields) != set(STAGE_SHAPES):
        raise ValueError("layer-4 relative-logit stage set differs")
    stages = {name: parse_stage(name, fields) for name, fields in stage_fields.items()}
    bridge_validation = json.loads(args.bridge_validation.read_text(encoding="utf-8"))
    if (bridge_validation.get("task") != "P1.418" or
            bridge_validation.get("capture_sha256") != capture_content_sha256(args.bridge_capture)):
        raise ValueError("P1.418 layer-4 attention bridge identity differs")
    _, bridge_fields = read_capture(args.bridge_capture)
    bridge_q_input = parse_stage("layer4_q_projection_input", bridge_fields["layer4_q_projection_input"])
    if stages["layer4_q_projection_input"] != bridge_q_input:
        raise ValueError("relative Q input differs from P1.418 layer-4 bridge")
    if not (
        stages["layer4_q_projection_input"]
        == stages["layer4_r_projection_input"]
        == stages["layer4_sink_projection_input"]
    ):
        raise ValueError("Q/R/sink projection inputs differ despite SWA source sharing")

    qkv_validation = json.loads(args.qkv_validation.read_text(encoding="utf-8"))
    if (qkv_validation.get("task") != "P1.420" or
            qkv_validation.get("capture_sha256") != capture_content_sha256(args.qkv_capture) or
            qkv_validation.get("model_sha256") != args.model_sha256):
        raise ValueError("P1.420 Q/K/V projection identity differs")
    qkv_metadata, qkv_fields = read_capture(args.qkv_capture)
    if qkv_metadata.get("format") != "inkling-layer4-qkv-projection-v1":
        raise ValueError("P1.420 Q/K/V capture format differs")
    prior_q = qkv_fields.get("layer4_q_projection_output")
    if prior_q is None:
        raise ValueError("P1.420 Q projection output is missing")
    prior_q_shape = tuple(int(value) for value in prior_q["shape"].split(","))
    prior_q_values = [float.fromhex(value) for value in prior_q["values_hex"].split(",")]
    if (prior_q.get("type") != "f32" or
            prior_q_shape != STAGE_SHAPES["layer4_q_projection_output"] or
            prior_q_values != stages["layer4_q_projection_output"]):
        raise ValueError("layer-4 Q raw projection differs from validated P1.420 output")

    q_epsilon = float.fromhex(metadata["q_l2_norm_epsilon_hex"])
    q_scale = float.fromhex(metadata["q_clip_scale_hex"])
    r_epsilon = float.fromhex(metadata["r_l2_norm_epsilon_hex"])
    r_scale = float.fromhex(metadata["r_clip_scale_hex"])
    if q_epsilon != q_scale or r_epsilon != r_scale:
        raise ValueError("clip L2 epsilon and output scale differ")
    q_error = validate_clip(
        stages["layer4_q_projection_output"],
        stages["layer4_q_clip_weight"],
        stages["layer4_qcur"],
        channels=128,
        heads=24,
        tokens=8,
        epsilon=q_epsilon,
        scale=q_scale,
    )
    r_error = validate_clip(
        stages["layer4_r_projection_output"],
        stages["layer4_r_clip_weight"],
        stages["layer4_rcur"],
        channels=16,
        heads=24,
        tokens=8,
        epsilon=r_epsilon,
        scale=r_scale,
    )

    bias = stages["layer4_relative_bias_weight"]
    rcur = stages["layer4_rcur"]
    table = stages["layer4_relative_table"]
    table_error = 0.0
    for token in range(8):
        for head in range(24):
            r_offset = token * 384 + head * 16
            for relative_index in range(1025):
                dot = 0.0
                if relative_index < 1024:
                    b_offset = relative_index * 16
                    for feature in range(16):
                        dot = f32(
                            dot
                            + f32(bias[b_offset + feature] * rcur[r_offset + feature])
                        )
                output_index = relative_index + 1025 * head + 1025 * 24 * token
                table_error = max(table_error, abs(table[output_index] - dot))

    sink = stages["layer4_sink_projection_output"]
    sub = stages["layer4_table_minus_sink"]
    subtract_error = 0.0
    for token in range(8):
        for head in range(24):
            sink_value = sink[token * 24 + head]
            for relative_index in range(1025):
                index = relative_index + 1025 * head + 1025 * 24 * token
                expected = f32(table[index] - sink_value)
                subtract_error = max(subtract_error, abs(sub[index] - expected))

    if q_error > 5e-5:
        raise ValueError(f"Q clipping reference mismatch: {q_error}")
    if r_error > 2e-5:
        raise ValueError(f"R clipping reference mismatch: {r_error}")
    if table_error > 1e-4:
        raise ValueError(f"relative-bias table dot-product mismatch: {table_error}")
    if subtract_error != 0.0:
        raise ValueError(
            f"relative table minus learned sink mismatch: {subtract_error}"
        )

    result = {
        "task": "P1.424",
        "result": "PASS layer-4 Q/R transforms and relative-logit input",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_hash,
        "capture_sha256": capture_content_sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "position_ids": list(range(8)),
        "visit_index": 0,
        "state_slot": 0,
        "q_clip_max_absolute_error": q_error,
        "r_clip_max_absolute_error": r_error,
        "relative_table_dot_max_absolute_error": table_error,
        "table_minus_sink_max_absolute_error": subtract_error,
        "projection_weight_metadata": weight_metadata,
        "q_projection_matches_p1420_bitwise": True,
        "relative_table_values_checked": 1025 * 24 * 8,
        "relative_logits_before_fused_attention": True,
        "fused_attention_claim": False,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.424; Q/R clipping and relative table/sink input validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
