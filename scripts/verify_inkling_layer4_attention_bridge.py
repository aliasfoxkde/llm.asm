#!/usr/bin/env python3
"""Validate the captured layer-4 to layer-4 attention bridge."""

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
GRAPH_SOURCE_SHA256 = "8cfa027b1bf853723bd76c82c22d8a253a40a785dda05c002a67d09dc51204c1"
GGML_VEC_SOURCE_SHA256 = "2422d2ab0ce6f9c1b78f478656bc1a2864d1374f8a339de127584c7349a4a869"
GGML_SIMD_SOURCE_SHA256 = "5b1106263759a83e779185b72567d629cb690eb0ccdb0040d635b156a605d465"
TRAILING_METADATA_KEYS = {
    "mix_query_count",
    "mix_state_count",
    "mix_score_scale_hex",
    "mix_score_max_bias",
    "layer4_q_weight_name",
    "layer4_q_norm_weight_name",
    "layer4_q_norm_op",
    "layer4_q_norm_eps_hex",
    "layer4_mix_weight_name",
    "layer4_k_weight_name",
    "layer4_k_norm_weight_name",
    "layer4_k_norm_op",
    "layer4_k_norm_eps_hex",
    "layer4_v_weight_name",
    "layer4_v_norm_weight_name",
    "layer4_v_norm_op",
    "layer4_v_norm_eps_hex",
}
STAGE_SHAPES = {
    "layer3_l_out": (2304, 8, 1, 1),
    "layer4_current_state_raw": (2304, 1, 8, 1),
    "layer4_mix_states": (2304, 2, 8, 1),
    "layer4_mix_queries": (2304, 1, 8, 1),
    "layer4_mix_scores": (2, 1, 8, 1),
    "layer4_mix_probabilities": (2, 1, 8, 1),
    "layer4_mix_output": (1, 2304, 8, 1),
    "layer4_q_norm_weight": (2304, 1, 1, 1),
    "layer4_q_projection_input": (2304, 8, 1, 1),
    "layer4_k_norm_weight": (2304, 1, 1, 1),
    "layer4_k_projection_input": (2304, 8, 1, 1),
    "layer4_v_norm_weight": (2304, 1, 1, 1),
    "layer4_v_projection_input": (2304, 8, 1, 1),
}
SOURCE_FRAGMENTS = (
    "ggml_tensor * states = mix_stack({cur});",
    "states = ggml_concat(ctx0, mix_stack(blocks), states, 1);",
    "ggml_tensor * queries = n_tokens == 1 ? query :",
    "ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);",
    "scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);",
    "return ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states)));",
    "inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);",
    "ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);",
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


def ggml_x5675_sse_dot(lhs: list[float], rhs: list[float]) -> float:
    """Match pinned GGML F32 SSE accumulation on the X5675 (no FMA)."""
    if len(lhs) != 2304 or len(rhs) != 2304:
        raise ValueError("the pinned attention dot width must be 2304")
    accumulators = [[0.0] * 4 for _ in range(8)]
    for base in range(0, 2304, 32):
        for vector in range(8):
            start = base + vector * 4
            for lane in range(4):
                index = start + lane
                product = f32(lhs[index] * rhs[index])
                accumulators[vector][lane] = f32(
                    accumulators[vector][lane] + product
                )
    for offset in (4, 2, 1):
        for vector in range(offset):
            for lane in range(4):
                accumulators[vector][lane] = f32(
                    accumulators[vector][lane] + accumulators[vector + offset][lane]
                )
    pair01 = f32(accumulators[0][0] + accumulators[0][1])
    pair23 = f32(accumulators[0][2] + accumulators[0][3])
    return f32(pair01 + pair23)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--llama-graph-source", type=Path, required=True)
    parser.add_argument("--ggml-vec-source", type=Path, required=True)
    parser.add_argument("--ggml-simd-source", type=Path, required=True)
    parser.add_argument("--layer3-ffn-capture", type=Path, required=True)
    parser.add_argument("--layer3-ffn-validation", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from the pinned Inkling fixture")
    model_source_hash = sha256(args.model_graph_source)
    graph_source_hash = sha256(args.llama_graph_source)
    ggml_vec_hash = sha256(args.ggml_vec_source)
    ggml_simd_hash = sha256(args.ggml_simd_source)
    if (
        model_source_hash != MODEL_SOURCE_SHA256
        or graph_source_hash != GRAPH_SOURCE_SHA256
        or ggml_vec_hash != GGML_VEC_SOURCE_SHA256
        or ggml_simd_hash != GGML_SIMD_SOURCE_SHA256
    ):
        raise ValueError("pinned upstream source identity differs")
    model_source = args.model_graph_source.read_text(encoding="utf-8")
    graph_source = args.llama_graph_source.read_text(encoding="utf-8")
    source = model_source + graph_source
    if any(fragment not in source for fragment in SOURCE_FRAGMENTS):
        raise ValueError("pinned source no longer defines the audited attention bridge")

    metadata, stage_fields = read_capture(args.capture)
    expected_metadata = {
        "format": "inkling-layer4-attention-bridge-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "mix_query_count": "1",
        "mix_state_count": "2",
        "mix_score_max_bias": "0",
        "layer4_q_norm_weight_name": "blk.4.attn_norm.weight",
        "layer4_q_norm_op": "RMS_NORM",
        "layer4_mix_weight_name": "blk.4.attn_res_query.weight",
        "layer4_q_weight_name": "blk.4.attn_q.weight",
        "layer4_k_weight_name": "blk.4.attn_k.weight",
        "layer4_k_norm_weight_name": "blk.4.attn_norm.weight",
        "layer4_k_norm_op": "RMS_NORM",
        "layer4_v_weight_name": "blk.4.attn_v.weight",
        "layer4_v_norm_weight_name": "blk.4.attn_norm.weight",
        "layer4_v_norm_op": "RMS_NORM",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("trace prompt, positions, or graph metadata differs")
    if set(stage_fields) != set(STAGE_SHAPES):
        raise ValueError("layer-4 attention capture stage set differs")
    stages = {name: parse_stage(name, fields) for name, fields in stage_fields.items()}

    layer3 = stages["layer3_l_out"]
    current_raw = stages["layer4_current_state_raw"]
    states = stages["layer4_mix_states"]
    queries = stages["layer4_mix_queries"]
    scores = stages["layer4_mix_scores"]
    probabilities = stages["layer4_mix_probabilities"]
    mixed = stages["layer4_mix_output"]
    norm_weights = {
        key: stages[f"layer4_{key}_norm_weight"] for key in ("q", "k", "v")
    }
    qkv_inputs = {
        key: stages[f"layer4_{key}_projection_input"] for key in ("q", "k", "v")
    }
    scale = float.fromhex(metadata["mix_score_scale_hex"])
    state_count = int(metadata["mix_state_count"])
    _, prior_fields = read_capture(args.layer3_ffn_capture)
    prior_validation = json.loads(args.layer3_ffn_validation.read_text(encoding="utf-8"))
    if prior_validation.get("task") != "P1.417" or prior_validation.get("capture_sha256") != capture_content_sha256(args.layer3_ffn_capture):
        raise ValueError("P1.417 layer-2 FFN capture identity differs")
    prior_l_out = parse_stage("layer3_l_out", prior_fields["l_out"])
    if layer3 != prior_l_out or current_raw != prior_l_out:
        raise ValueError("layer-4 mixer input differs from P1.417 layer-2 l_out")
    score_error = 0.0
    score_relative_error = 0.0
    softmax_error = 0.0
    current_state_error = 0.0
    query_repeat_exact = True
    mix_error = 0.0
    projection_input_error = 0.0
    for token in range(8):
        query = queries[token * 2304 : (token + 1) * 2304]
        query_repeat_exact &= query == queries[:2304]
        logits: list[float] = []
        for state in range(state_count):
            offset = (token * state_count + state) * 2304
            row = states[offset : offset + 2304]
            dot = ggml_x5675_sse_dot(row, query)
            score_actual = scores[token * state_count + state]
            score_error = max(score_error, abs(score_actual - dot))
            score_relative_error = max(
                score_relative_error,
                abs(score_actual - dot) / max(abs(score_actual), 1e-12),
            )
            logits.append(scores[token * state_count + state] * scale)
            if state == state_count - 1:
                source_row = layer3[token * 2304 : (token + 1) * 2304]
                mean_square = sum(value * value for value in source_row) / 2304
                inverse = f32(1.0 / math.sqrt(mean_square + 1e-6))
                for actual, value in zip(row, source_row, strict=True):
                    expected = f32(value * inverse)
                    current_state_error = max(
                        current_state_error, abs(actual - expected)
                    )
        maximum = max(logits)
        exponentials = [math.exp(value - maximum) for value in logits]
        total = sum(exponentials)
        for state in range(state_count):
            expected = f32(exponentials[state] / total)
            softmax_error = max(
                softmax_error, abs(probabilities[token * state_count + state] - expected)
            )
        for channel in range(2304):
            expected = 0.0
            for state in range(state_count):
                activation = states[(token * state_count + state) * 2304 + channel]
                probability = probabilities[token * state_count + state]
                expected = f32(expected + f32(activation * probability))
            mix_error = max(mix_error, abs(mixed[token * 2304 + channel] - expected))
        mixed_row = mixed[token * 2304 : (token + 1) * 2304]
        mean_square = sum(value * value for value in mixed_row) / 2304
        for key in ("q", "k", "v"):
            epsilon = float.fromhex(metadata[f"layer4_{key}_norm_eps_hex"])
            inverse = f32(1.0 / math.sqrt(mean_square + epsilon))
            for channel, value in enumerate(mixed_row):
                normalized = f32(value * inverse)
                expected = f32(normalized * norm_weights[key][channel])
                projection_input_error = max(
                    projection_input_error,
                    abs(qkv_inputs[key][token * 2304 + channel] - expected),
                )

    probability_sum_error = max(
        abs(sum(probabilities[token * state_count : (token + 1) * state_count]) - 1.0)
        for token in range(8)
    )
    if not query_repeat_exact:
        raise ValueError("single-query attention unexpectedly varies across tokens")
    if current_state_error > 5e-6:
        raise ValueError(
            f"layer-3 output RMSNorm state mismatch: {current_state_error}"
        )
    if score_error != 0.0:
        raise ValueError(
            "attention score differs from pinned X5675 SSE accumulation: "
            f"{score_error} absolute / {score_relative_error} relative"
        )
    if softmax_error > 1e-6 or probability_sum_error > 1e-6:
        raise ValueError("attention softmax probability reference mismatch")
    if mix_error != 0.0:
        raise ValueError(f"attention weighted-state output mismatch: {mix_error}")
    if projection_input_error > 2e-6:
        raise ValueError(
            f"Q normalization and weight input mismatch: {projection_input_error}"
        )

    result = {
        "task": "P1.418",
        "result": "PASS layer-3 to layer-4 attention bridge",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": model_source_hash,
        "llama_graph_source_sha256": graph_source_hash,
        "ggml_vec_source_sha256": ggml_vec_hash,
        "ggml_simd_source_sha256": ggml_simd_hash,
        "capture_sha256": sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "position_ids": list(range(8)),
        "visit_index": 0,
        "state_slot": 0,
        "layer4_attention_states": 2,
        "layer4_query_count": 1,
        "query_repeat_bitwise_equal": query_repeat_exact,
        "current_state_rms_norm_max_absolute_error": current_state_error,
        "raw_attention_score_dot_max_absolute_error": score_error,
        "raw_attention_score_dot_max_relative_error": score_relative_error,
        "score_accumulation": "pinned GGML SSE, 8x4 accumulators, no FMA on X5675",
        "attention_softmax_max_absolute_error": softmax_error,
        "probability_sum_max_absolute_error": probability_sum_error,
        "weighted_state_mix_max_absolute_error": mix_error,
        "qkv_projection_input_norm_and_weight_max_absolute_error": projection_input_error,
        "q_projection_input_shape": list(STAGE_SHAPES["layer4_q_projection_input"]),
        "k_projection_input_shape": list(STAGE_SHAPES["layer4_k_projection_input"]),
        "v_projection_input_shape": list(STAGE_SHAPES["layer4_v_projection_input"]),
        "quantized_qkv_projection_independent_oracle": False,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.418; attention mixer and Q/K/V normalization boundaries validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
