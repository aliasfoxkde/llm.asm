#!/usr/bin/env python3
"""Verify the exact layer-11 IQ3_XXS gate/up matrix input and bridges."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_input_audit import parse_weighted
from verify_inkling_ffn_router_topk_capture import parse
from verify_inkling_ffn_router_weight_norm_capture import MODEL_SHA256, SOURCE_REVISION

SLOTS = ("11", "29", "41")
INPUT_WIDTH = 2304
TOKENS = 8
TOP_K = 8
P226_SHA256 = "61ffd8c58dc276b0d037617042470892751977cb21759d9cde83b2901b06f359"
P231_SHA256 = "550941e39181f1ce839f3a21b68580217b7531749c83d1a51406ed0c5298b2c0"
P240_SHA256 = "d1c327d9d741171ec0b7eb55ce894eadbf2a4960b4c80f3a0b31e76f82a4bbd2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_bitwise_match(
    label: str, expected: np.ndarray, actual: np.ndarray, slot: str
) -> None:
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    if expected.shape != actual.shape or expected.tobytes() != actual.tobytes():
        raise AssertionError(f"{label} differs at slot {slot}")


def validate(
    model: Path, trace: Path, p226_trace: Path, p231_trace: Path, p240_trace: Path
) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    for path, expected, label in (
        (p226_trace, P226_SHA256, "P1.226"),
        (p231_trace, P231_SHA256, "P1.231"),
        (p240_trace, P240_SHA256, "P1.240"),
    ):
        if sha256(path) != expected:
            raise ValueError(f"{label} trace hash mismatch")

    metadata, visits = parse(trace, "inkling-ffn-gate-up-input-capture-v1")
    p226_meta, p226_visits = parse_weighted(p226_trace)
    p231_meta, p231_visits = parse(p231_trace, "inkling-ffn-router-topk-capture-v1")
    p240_meta, p240_visits = parse(p240_trace, "inkling-ffn-situ-capture-v1")
    if metadata.get("source_revision") != SOURCE_REVISION or metadata.get(
        "prompt_token_count"
    ) != str(TOKENS):
        raise ValueError("gate/up capture source/prompt pin differs")
    if (
        metadata.get("weight_name") != "blk.11.ffn_gate_up_exps.weight"
        or metadata.get("weight_type") != "IQ3_XXS"
    ):
        raise ValueError("gate/up weight identity differs")
    for pin in (p226_meta, p231_meta, p240_meta):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get(
            "prompt_token_count"
        ) != str(TOKENS):
            raise ValueError("prior capture source/prompt pin differs")
        if pin.get("state_slots") != ",".join(SLOTS):
            raise ValueError("prior capture state slots differ")
    if metadata.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("gate/up state slots differ")
    if any(
        set(items) != set(SLOTS) for items in (p226_visits, p231_visits, p240_visits)
    ):
        raise ValueError("prior capture visits differ")

    results = []
    for slot in SLOTS:
        roles = visits[slot]["roles"]
        if set(roles) != {
            "gate_up_activation_input",
            "selected_experts",
            "gate_up_projection",
        }:
            raise ValueError(f"gate/up capture roles differ at slot {slot}")
        activation_record = roles["gate_up_activation_input"]
        ids_record = roles["selected_experts"]
        projection_record = roles["gate_up_projection"]
        if (
            activation_record["meta"].get("op") != "RESHAPE"
            or activation_record["meta"].get("type") != "f32"
            or activation_record["meta"].get("shape") != "2304,1,8,1"
        ):
            raise ValueError(
                f"gate/up activation tensor contract differs at slot {slot}"
            )
        if (
            ids_record["meta"].get("op") != "VIEW"
            or ids_record["meta"].get("type") != "i32"
            or ids_record["meta"].get("node_name") != f"ffn_moe_topk-{slot}"
            or ids_record["meta"].get("shape") != "8,8,1,1"
        ):
            raise ValueError(f"gate/up expert ID contract differs at slot {slot}")
        if (
            projection_record["meta"].get("op") != "MUL_MAT_ID"
            or projection_record["meta"].get("type") != "f32"
            or projection_record["meta"].get("shape") != "2304,8,8,1"
        ):
            raise ValueError(f"gate/up projection contract differs at slot {slot}")
        activation = activation_record["values"]
        ids = ids_record["values"]
        projection = projection_record["values"]
        if (
            activation.size != INPUT_WIDTH * TOKENS
            or ids.size != TOKENS * TOP_K
            or projection.size != INPUT_WIDTH * TOKENS * TOP_K
            or not np.isfinite(activation).all()
            or not np.isfinite(projection).all()
        ):
            raise ValueError(f"gate/up tensor values malformed at slot {slot}")
        p226_activation = np.fromiter(
            (
                float.fromhex(item)
                for item in p226_visits[slot]["roles"]["weighted_output"][
                    "values_hex"
                ].split(",")
            ),
            dtype=np.float32,
        )
        p231_ids = p231_visits[slot]["roles"]["selected_experts"]["values"]
        p240_projection = p240_visits[slot]["roles"]["merged_gate_up"]["values"]
        require_bitwise_match(
            "gate/up input vs P1.226", p226_activation, activation, slot
        )
        require_bitwise_match("gate/up IDs vs P1.231", p231_ids, ids, slot)
        require_bitwise_match(
            "gate/up projection vs P1.240", p240_projection, projection, slot
        )
        prior_node = p226_visits[slot]["roles"]["weighted_output"]["node_name"]
        if activation_record["meta"].get("node_name") != prior_node + " (reshaped)":
            raise ValueError(
                f"gate/up input reshape ancestry label differs at slot {slot}"
            )
        results.append(
            {
                "state_slot": int(slot),
                "activation_values": int(activation.size),
                "expert_ids": int(ids.size),
                "projection_values": int(projection.size),
                "input_is_p226_weighted_norm_bitwise": True,
                "input_op_is_reshape_only": True,
                "selected_expert_ids_match_p231_bitwise": True,
                "projection_output_matches_p240_bitwise": True,
            }
        )
    return {
        "task": "P1.244",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "direct MUL_MAT_ID input plus P1.226 norm, P1.231 top-k and P1.240 projection captures",
        "visits": results,
        "hadamard_transform_observed": False,
        "full_runtime_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--p226-trace", type=Path, required=True)
    parser.add_argument("--p231-trace", type=Path, required=True)
    parser.add_argument("--p240-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(
        args.model, args.trace, args.p226_trace, args.p231_trace, args.p240_trace
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS exact IQ3_XXS gate/up matrix input and output bridges at slots 11/29/41"
    )


if __name__ == "__main__":
    main()
