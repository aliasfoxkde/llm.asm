#!/usr/bin/env python3
"""Validate the model-backed MoE-to-post-convolution graph bridge."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_topk_capture import parse
from verify_inkling_ffn_router_weight_norm_capture import MODEL_SHA256, SOURCE_REVISION

SLOTS = ("11", "29", "41")
EMBEDDING = 2304
EXPERTS = 128
TOP_K = 8
POST_CONV_VALUES = 8 * EMBEDDING
WEIGHT_SCALE = 8.0
CONV_TRACE_HASHES = (
    "44a62cebfa80c8adc1c5fb59cb989e34ee9aca80b69b8c3dd70a8a5281f8b32e",
    "2d35739602c1c78979563ef1ad1687738ee6bd98b194e83c8ca513009039b64f",
    "4c5b63c5fe749e8f44adc2c6b95f00113cf767d6f02294312043d607a9a554c1",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_post_conv_output(values: np.ndarray) -> dict:
    output = np.asarray(values, dtype=np.float32).reshape(-1)
    if output.size != POST_CONV_VALUES:
        raise ValueError(
            f"post-convolution output has {output.size} values; expected {POST_CONV_VALUES}"
        )
    if not np.isfinite(output).all():
        raise ValueError("post-convolution output contains non-finite values")
    return {
        "ffn_post_conv_values": int(output.size),
        "ffn_post_conv_max_abs": float(np.max(np.abs(output.astype(np.float64)))),
    }


def aggregate_ordered_experts(weighted_values: np.ndarray, actual: np.ndarray) -> dict:
    # GGML's captured tensor is [embedding, expert, token], so token-major storage is [token, expert, embedding].
    experts = np.asarray(weighted_values, dtype=np.float32).reshape(8, TOP_K, EMBEDDING)
    output = np.asarray(actual, dtype=np.float32).reshape(8, EMBEDDING)
    if not np.isfinite(experts).all() or not np.isfinite(output).all():
        raise ValueError("expert aggregate contains non-finite values")
    expected = experts[:, 0, :].copy()
    for expert in range(1, TOP_K):
        expected = np.add(expected, experts[:, expert, :], dtype=np.float32)
    if expected.tobytes() != output.tobytes():
        mismatch = int(np.count_nonzero(expected != output))
        raise AssertionError(f"ordered F32 expert aggregation differs at {mismatch} values")
    return {"aggregated_values": int(output.size), "ordered_f32_reduction_bitwise_match": True}


def parse_conv_input(path: Path, expected_slot: int) -> np.ndarray:
    if sha256(path) != CONV_TRACE_HASHES[(11, 29, 41).index(expected_slot)]:
        raise ValueError(f"convolution input evidence hash mismatch for slot {expected_slot}")
    opener = gzip.open if path.suffix == ".gz" else open
    record: dict[str, str] = {}
    with opener(path, "rt") as stream:
        for line in stream:
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator or key in record:
                raise ValueError("convolution trace has malformed or duplicate fields")
            record[key] = value
    expected = {
        "format": "inkling-static-conv-trace-v1",
        "physical_layer": "11",
        "state_slot": str(expected_slot),
        "channel_offset": "4352",
        "channels": "2304",
        "history_len": "3",
        "token_count": "8",
        "prompt_token_count": "8",
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"convolution trace {key} differs for slot {expected_slot}")
    return np.asarray(
        [float.fromhex(item) for item in record["current_hex"].split(",")], dtype=np.float32
    )


def validate_product(
    expert_outputs: np.ndarray,
    normalized_weights: np.ndarray,
    applied_weights: np.ndarray,
    actual: np.ndarray,
) -> dict:
    expert_outputs = np.asarray(expert_outputs, dtype=np.float32).reshape(8, TOP_K, EMBEDDING)
    normalized_weights = np.asarray(normalized_weights, dtype=np.float32).reshape(8, TOP_K)
    applied_weights = np.asarray(applied_weights, dtype=np.float32).reshape(8, TOP_K)
    actual = np.asarray(actual, dtype=np.float32).reshape(8, TOP_K, EMBEDDING)
    if not all(
        np.isfinite(values).all()
        for values in (expert_outputs, normalized_weights, applied_weights, actual)
    ):
        raise ValueError("expert weighting trace contains non-finite values")
    expected_applied = (normalized_weights * np.float32(WEIGHT_SCALE)).astype(np.float32)
    if applied_weights.tobytes() != expected_applied.tobytes():
        raise AssertionError(
            "applied router weights differ from normalized weights times pinned scale 8"
        )
    expected = (expert_outputs * applied_weights[:, :, None]).astype(np.float32)
    if actual.tobytes() != expected.tobytes():
        mismatch = int(np.count_nonzero(actual != expected))
        max_error = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
        raise AssertionError(
            f"weighted expert output differs at {mismatch} values; max error={max_error}"
        )
    return {
        "tokens": 8,
        "embedding_width": EMBEDDING,
        "selected_experts_per_token": TOP_K,
        "weighted_values": int(actual.size),
        "router_weight_scale": WEIGHT_SCALE,
        "applied_weights_bitwise_match_scale": True,
        "weighted_output_bitwise_match_f32_mul": True,
    }


def validate(model: Path, trace: Path, normalized_trace: Path, conv_traces: list[Path]) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-moe-aggregate-capture-v1")
    prior_metadata, prior_visits = parse(
        normalized_trace, "inkling-ffn-router-weight-norm-capture-v1"
    )
    for pin in (metadata, prior_metadata):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get("prompt_token_count") != "8":
            raise ValueError("source/prompt pin mismatch")
    if metadata.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("expert-weighting visit slots differ")
    if len(conv_traces) != len(SLOTS):
        raise ValueError("exactly three layer-11 convolution input captures are required")
    if (
        metadata.get("embedding_width") != str(EMBEDDING)
        or metadata.get("expert_count") != str(EXPERTS)
        or metadata.get("top_k") != str(TOP_K)
    ):
        raise ValueError("model dimensions differ")
    results = []
    for slot in SLOTS:
        visit = visits[slot]
        expected_roles = {
            "expert_outputs",
            "normalized_weights",
            "applied_weights",
            "weighted_expert_outputs",
            "ffn_moe_aggregated_output",
            "ffn_post_conv_output",
        }
        if set(visit["roles"]) != expected_roles:
            raise ValueError(f"expert-weighting roles differ at slot {slot}")
        expert, normalized, applied, weighted = (
            visit["roles"][name]
            for name in (
                "expert_outputs",
                "normalized_weights",
                "applied_weights",
                "weighted_expert_outputs",
            )
        )
        contracts = {
            "expert_outputs": (f"ffn_moe_down-{slot}", "MUL_MAT_ID", "f32", "2304,8,8,1"),
            "normalized_weights": (f"ffn_moe_weights_norm-{slot}", "DIV", "f32", "8,8,1,1"),
            "applied_weights": (f"ffn_moe_weights_scaled-{slot}", "SCALE", "f32", "1,8,8,1"),
            "weighted_expert_outputs": (f"ffn_moe_weighted-{slot}", "MUL", "f32", "2304,8,8,1"),
            "ffn_moe_aggregated_output": (f"ffn_moe_out-{slot}", "ADD", "f32", "2304,8,1,1"),
            "ffn_post_conv_output": (f"ffn_out-{slot}", "SCALE", "f32", "2304,8,1,1"),
        }
        for name, record in visit["roles"].items():
            actual_contract = (
                record["meta"].get("node_name"),
                record["meta"].get("op"),
                record["meta"].get("type"),
                record["meta"].get("shape"),
            )
            if actual_contract != contracts[name]:
                raise ValueError(f"{name} contract differs at slot {slot}: {actual_contract}")
            if record["values"] is None:
                raise ValueError(f"{name} values missing at slot {slot}")
        prior = prior_visits[slot]["roles"]["normalized_weights"]["values"]
        if normalized["values"].tobytes() != prior.tobytes():
            raise ValueError(f"P1.233 normalized-weight bridge differs at slot {slot}")
        result = validate_product(
            expert["values"], normalized["values"], applied["values"], weighted["values"]
        )
        aggregated = visit["roles"]["ffn_moe_aggregated_output"]["values"]
        aggregate_result = aggregate_ordered_experts(weighted["values"], aggregated)
        conv_current = parse_conv_input(conv_traces[SLOTS.index(slot)], int(slot))
        if aggregated.tobytes() != conv_current.tobytes():
            raise ValueError(
                f"aggregated expert output does not bitwise match convolution input at slot {slot}"
            )
        post_conv = validate_post_conv_output(visit["roles"]["ffn_post_conv_output"]["values"])
        result["state_slot"] = int(slot)
        result["graph"] = "MUL(MUL_MAT_ID expert-down output, SCALE(normalized router weights, 8))"
        result["weighted_output_values"] = int(weighted["values"].size)
        result.update(post_conv)
        result.update(aggregate_result)
        result["aggregate_matches_convolution_input_bitwise"] = True
        results.append(result)
    return {
        "task": "P1.237",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "source-ordered F32 expert reduction and exact bridge to model-backed convolution input",
        "visits": results,
        "ffn_post_convolution_arithmetic_independently_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--normalized-trace", type=Path, required=True)
    parser.add_argument("--conv-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.normalized_trace, args.conv_traces)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS ordered expert aggregation into convolution input at slots 11/29/41")


if __name__ == "__main__":
    main()
