#!/usr/bin/env python3
"""Validate the positioned layer-4 selected-expert FFN capture."""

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
MOE_SOURCE_SHA256 = "8cfa027b1bf853723bd76c82c22d8a253a40a785dda05c002a67d09dc51204c1"
STAGE_SHAPES = {
    "selected_experts": ((8, 8, 1, 1), "i32"),
    "selected_weights": ((1, 8, 8, 1), "f32"),
    "normalized_weights": ((8, 8, 1, 1), "f32"),
    "scaled_weights": ((1, 8, 8, 1), "f32"),
    "gate_up": ((2304, 8, 8, 1), "f32"),
    "gate": ((1152, 8, 8, 1), "f32"),
    "up": ((1152, 8, 8, 1), "f32"),
    "situ": ((1152, 8, 8, 1), "f32"),
    "down": ((2304, 8, 8, 1), "f32"),
    "weighted_experts": ((2304, 8, 8, 1), "f32"),
    "moe_output": ((2304, 8, 1, 1), "f32"),
}
MODEL_FRAGMENTS = (
    "LLM_FFN_SITU, true,",
    "hparams.expert_weights_scale,",
    "LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,",
    "layer.ffn_gate_up_exps",
    "layer.ffn_down_exps",
)
MOE_FRAGMENTS = (
    "ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, ids, mm_ids, cached);",
    "cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);",
    "up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);",
    "const float beta = hparams.situ_beta;",
    "const float lb   = hparams.situ_linear_beta;",
    "cur = ggml_mul(ctx0, act, up);",
    'cb(cur, "ffn_moe_situ", il);',
    'cb(experts, "ffn_moe_down", il);',
    'cb(weights, "ffn_moe_weights_norm", il);',
    'cb(weights, "ffn_moe_weights_scaled", il);',
    'cb(experts, "ffn_moe_weighted", il);',
    'cb(moe_out, "ffn_moe_out", il);',
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_content_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_capture(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        lines = source.read().splitlines()
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, str]] = {}
    metadata_keys = {
        "situ_beta",
        "situ_linear_beta",
        "expert_weights_scale",
        "gate_up_weight_name",
        "gate_up_weight_type",
        "gate_up_weight_type_id",
        "gate_up_weight_shape",
        "gate_up_weight_bytes",
        "down_weight_name",
        "down_weight_type",
        "down_weight_type_id",
        "down_weight_shape",
        "down_weight_bytes",
        "selected_expert_count",
        "token_count",
        *(
            f"callback_{i}_{kind}"
            for i in range(11)
            for kind in ("requests", "observations")
        ),
    }
    index = 0
    while index < len(lines):
        key, _, value = lines[index].partition("\t")
        if key == "stage":
            name = value
            fields: dict[str, str] = {}
            index += 1
            while index < len(lines) and not lines[index].startswith("stage\t"):
                field, separator, content = lines[index].partition("\t")
                if not separator:
                    raise ValueError(f"malformed trace line in stage {name}")
                if field in metadata_keys:
                    metadata[field] = content
                else:
                    fields[field] = content
                index += 1
            stages[name] = fields
            continue
        if key and value:
            metadata[key] = value
        index += 1
    return metadata, stages


def parse_stage(name: str, fields: dict[str, str]) -> list[float] | list[int]:
    expected_shape, expected_type = STAGE_SHAPES[name]
    shape = tuple(int(value) for value in fields["shape"].split(","))
    if shape != expected_shape or fields.get("type") != expected_type:
        raise ValueError(f"{name} type/shape differs: {fields.get('type')} {shape}")
    value_key = "values_int" if expected_type == "i32" else "values_hex"
    if value_key not in fields:
        raise ValueError(f"{name} lacks {value_key}")
    if expected_type == "i32":
        values: list[float] | list[int] = [
            int(value) for value in fields[value_key].split(",")
        ]
    else:
        values = [float.fromhex(value) for value in fields[value_key].split(",")]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{name} contains non-finite F32 values")
    if len(values) != math.prod(shape):
        raise ValueError(f"{name} element count differs from shape")
    return values


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--moe-source", type=Path, required=True)
    parser.add_argument("--router-capture", type=Path, required=True)
    parser.add_argument("--router-validation", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from the pinned Inkling fixture")
    model_source_hash = sha256(args.model_graph_source)
    moe_source_hash = sha256(args.moe_source)
    if model_source_hash != MODEL_SOURCE_SHA256 or moe_source_hash != MOE_SOURCE_SHA256:
        raise ValueError("pinned Inkling or MoE source identity differs")
    model_source = args.model_graph_source.read_text(encoding="utf-8")
    moe_source = args.moe_source.read_text(encoding="utf-8")
    if any(fragment not in model_source for fragment in MODEL_FRAGMENTS):
        raise ValueError("pinned Inkling model no longer describes this FFN path")
    if any(fragment not in moe_source for fragment in MOE_FRAGMENTS):
        raise ValueError("pinned MoE graph no longer describes captured operations")

    metadata, stage_fields = read_capture(args.capture)
    expected_metadata = {
        "format": "inkling-layer4-moe-ffn-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "situ_beta": "4.000000",
        "situ_linear_beta": "25.000000",
        "expert_weights_scale": "8.000000",
        "selected_expert_count": "8",
        "token_count": "8",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(
            "trace model metadata, prompt, positions or cache slot differs"
        )
    expected_expert_weights = {
        "gate_up_weight_name": "blk.4.ffn_gate_up_exps.weight",
        "gate_up_weight_shape": "2304,2304,128,1",
        "down_weight_name": "blk.4.ffn_down_exps.weight",
        "down_weight_shape": "1152,2304,128,1",
    }
    if any(metadata.get(key) != value for key, value in expected_expert_weights.items()):
        raise ValueError("active expert matrix names or shapes differ")
    expert_weight_metadata = {}
    for name in ("gate_up", "down"):
        type_id = int(metadata[f"{name}_weight_type_id"])
        byte_count = int(metadata[f"{name}_weight_bytes"])
        if type_id < 0 or byte_count <= 0 or not metadata.get(f"{name}_weight_type"):
            raise ValueError(f"{name} expert weight metadata is invalid")
        expert_weight_metadata[name] = {
            "name": metadata[f"{name}_weight_name"],
            "type": metadata[f"{name}_weight_type"],
            "type_id": type_id,
            "shape": [int(x) for x in metadata[f"{name}_weight_shape"].split(",")],
            "bytes": byte_count,
        }
    if set(stage_fields) != set(STAGE_SHAPES):
        raise ValueError("FFN capture stage set differs")
    stages = {name: parse_stage(name, stage) for name, stage in stage_fields.items()}
    router_metadata, router_fields = read_capture(args.router_capture)
    if router_metadata.get("format") != "inkling-layer4-moe-router-v1":
        raise ValueError("P1.432 router trace identity differs")
    router_validation = json.loads(args.router_validation.read_text(encoding="utf-8"))
    if (
        router_validation.get("task") != "P1.432"
        or router_validation.get("capture_sha256")
        != capture_content_sha256(args.router_capture)
    ):
        raise ValueError("P1.432 router capture identity differs")
    router_ids = parse_stage("selected_experts", router_fields["selected_experts"])
    router_weights = parse_stage("selected_weights", router_fields["selected_weights"])
    if (
        stages["selected_experts"] != router_ids
        or stages["selected_weights"] != router_weights
    ):
        raise ValueError("expert FFN selected routes differ from P1.432 router capture")
    for i in range(11):
        requests = int(metadata[f"callback_{i}_requests"])
        observations = int(metadata[f"callback_{i}_observations"])
        if requests <= 0 or requests != observations:
            raise ValueError(
                f"expert FFN callback {i} request/observation counts differ"
            )
    gate_up = stages["gate_up"]
    gate = stages["gate"]
    up = stages["up"]
    situ = stages["situ"]
    down = stages["down"]
    weighted = stages["weighted_experts"]
    moe_output = stages["moe_output"]
    selected_experts = stages["selected_experts"]
    selected_weights = stages["selected_weights"]
    normalized_weights = stages["normalized_weights"]
    scaled_weights = stages["scaled_weights"]
    float_stages = (
        gate_up,
        gate,
        up,
        situ,
        down,
        weighted,
        moe_output,
        selected_weights,
        normalized_weights,
        scaled_weights,
    )
    if any(
        any(not isinstance(value, float) for value in stage) for stage in float_stages
    ):
        raise ValueError("floating-point stage has a non-F32 parsed value")
    if any(not isinstance(value, int) for value in selected_experts):
        raise ValueError("selected expert IDs are not I32")

    # Gate/up are views into the concatenated gate_up projection, not copied values.
    slice_width = 2304
    half_width = 1152
    gate_view: list[float] = []
    up_view: list[float] = []
    for token in range(8):
        for expert in range(8):
            start = (token * 8 + expert) * slice_width
            gate_view.extend(gate_up[start : start + half_width])
            up_view.extend(gate_up[start + half_width : start + slice_width])
    if gate != gate_view or up != up_view:
        raise ValueError("gate/up views do not match the captured merged projection")

    beta = float(metadata["situ_beta"])
    linear_beta = float(metadata["situ_linear_beta"])
    scale_factor = float(metadata["expert_weights_scale"])
    inv_beta = f32(1.0 / beta)
    inv_linear_beta = f32(1.0 / linear_beta)
    situ_error = 0.0
    for gate_value, up_value, actual in zip(gate, up, situ, strict=True):
        gate_tanh = f32(math.tanh(f32(gate_value * inv_beta)))
        gate_scale = f32(beta * gate_tanh)
        gate_activation = f32(gate_scale * f32(sigmoid(gate_value)))
        up_tanh = f32(math.tanh(f32(up_value * inv_linear_beta)))
        up_activation = f32(linear_beta * up_tanh)
        reference = f32(gate_activation * up_activation)
        situ_error = max(situ_error, abs(actual - reference))
    if situ_error > 2e-5:
        raise ValueError(
            f"SiTU activation differs from scalar F32 reference: {situ_error}"
        )

    ids = selected_experts
    max_normalized_weight_error = 0.0
    for token in range(8):
        token_ids = ids[token * 8 : (token + 1) * 8]
        if len(set(token_ids)) != 8 or any(
            expert < 0 or expert >= 128 for expert in token_ids
        ):
            raise ValueError(f"expert IDs invalid or duplicated at token {token}")
        selected = selected_weights[token * 8 : (token + 1) * 8]
        normalized = normalized_weights[token * 8 : (token + 1) * 8]
        scaled = scaled_weights[token * 8 : (token + 1) * 8]
        if any(weight < 0.0 for weight in selected):
            raise ValueError(f"negative selected route weight at token {token}")
        denominator = 0.0
        for weight in selected:
            denominator = f32(denominator + weight)
        denominator = max(denominator, 6.103515625e-5)
        if abs(sum(normalized) - 1.0) > 1e-6:
            raise ValueError(
                f"normalized route weights do not sum to one at token {token}"
            )
        for raw, norm, scale in zip(selected, normalized, scaled, strict=True):
            max_normalized_weight_error = max(
                max_normalized_weight_error, abs(norm - f32(raw / denominator))
            )
            if abs(norm * scale_factor - scale) > 1e-6:
                raise ValueError("expert weight scale does not match GGUF metadata")
            if norm <= 0.0 or raw <= 0.0:
                raise ValueError("selected route weight must be positive")
    if max_normalized_weight_error > 1e-6:
        raise ValueError(
            f"normalized route weights differ from scalar reference: {max_normalized_weight_error}"
        )

    expected_weighted: list[float] = []
    max_weight_error = 0.0
    for token in range(8):
        for expert in range(8):
            scalar_weight = scaled_weights[token * 8 + expert]
            offset = (token * 8 + expert) * 2304
            for feature in range(2304):
                reference = f32(down[offset + feature] * scalar_weight)
                actual = weighted[offset + feature]
                expected_weighted.append(reference)
                max_weight_error = max(max_weight_error, abs(actual - reference))
    if max_weight_error != 0.0:
        raise ValueError(
            f"expert weight multiplication is not bitwise exact: {max_weight_error}"
        )

    max_output_error = 0.0
    for token in range(8):
        for feature in range(2304):
            offset = token * 8 * 2304 + feature
            accumulator = expected_weighted[offset]
            for expert in range(1, 8):
                accumulator = f32(
                    accumulator + expected_weighted[offset + expert * 2304]
                )
            actual = moe_output[token * 2304 + feature]
            max_output_error = max(max_output_error, abs(actual - accumulator))
    if max_output_error != 0.0:
        raise ValueError(f"ordered expert aggregation differs: {max_output_error}")

    result = {
        "task": "P1.433",
        "result": "PASS layer-4 selected-expert SITU, down projection and MoE combine",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": model_source_hash,
        "moe_graph_source_sha256": moe_source_hash,
        "capture_sha256": capture_content_sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "router_capture_sha256": capture_content_sha256(args.router_capture),
        "expert_weight_metadata": expert_weight_metadata,
        "expert_route_ids_match_p1_432_bitwise": True,
        "selected_weights_match_p1_432_bitwise": True,
        "callback_counts_match": True,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "visit_index": 0,
        "state_slot": 0,
        "selected_experts_per_token": 8,
        "selected_expert_ids_unique_in_range": True,
        "gate_and_up_views_bitwise_match_merged_projection": True,
        "situ_beta": beta,
        "situ_linear_beta": linear_beta,
        "situ_max_absolute_error": situ_error,
        "expert_weights_scale": scale_factor,
        "normalized_route_weight_max_absolute_error": max_normalized_weight_error,
        "down_projection_weighted_output_bitwise_exact": True,
        "ordered_expert_aggregation_bitwise_exact": True,
        "expert_matmul_independent_oracle": False,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.433; SiTU, selected-expert weighting and MoE aggregation validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
