#!/usr/bin/env python3
"""Bridge SITU output, expert IDs and down projection across pinned captures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_ffn_moe_aggregate_capture import parse as parse_weighted
from verify_inkling_ffn_router_topk_capture import parse as parse_trace
from verify_inkling_ffn_router_weight_norm_capture import MODEL_SHA256, SOURCE_REVISION
from verify_inkling_iq4_nl_moe_multitoken_projection import parse_capture, values

SLOTS = ("11", "29", "41")
TOKENS = 8
TOP_K = 8
WIDTH = 1152
EMBEDDING = 2304
P185_SHA256 = "6b9e2612e7b8ea6623922dcf13783664a7d9634ed75d93bf2db626ce9e59b8e2"
P231_SHA256 = "550941e39181f1ce839f3a21b68580217b7531749c83d1a51406ed0c5298b2c0"
P234_SHA256 = "dad72038fd5287985911ed4aa5376baefee15ba80fe313c62f1bd56f75dd223e"
P240_SHA256 = "d1c327d9d741171ec0b7eb55ce894eadbf2a4960b4c80f3a0b31e76f82a4bbd2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_bridge(name: str, expected: np.ndarray, actual: np.ndarray) -> None:
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    if expected.shape != actual.shape or expected.tobytes() != actual.tobytes():
        raise AssertionError(f"{name} does not match bitwise")


def validate_visit(
    situ: np.ndarray,
    route_activation: np.ndarray,
    selected_ids: np.ndarray,
    route_ids: np.ndarray,
    down_output: np.ndarray,
    route_projection: np.ndarray,
    prior_down_output: np.ndarray,
) -> dict:
    expected_activation_shape = (TOKENS, TOP_K, WIDTH)
    expected_output_shape = (TOKENS, TOP_K, EMBEDDING)
    situ = np.asarray(situ, dtype=np.float32).reshape(expected_activation_shape)
    route_activation = np.asarray(route_activation, dtype=np.float32).reshape(
        expected_activation_shape
    )
    selected_ids = np.asarray(selected_ids, dtype=np.int32).reshape(TOKENS, TOP_K)
    route_ids = np.asarray(route_ids, dtype=np.int32).reshape(TOKENS, TOP_K)
    down_output = np.asarray(down_output, dtype=np.float32).reshape(
        expected_output_shape
    )
    route_projection = np.asarray(route_projection, dtype=np.float32).reshape(
        expected_output_shape
    )
    prior_down_output = np.asarray(prior_down_output, dtype=np.float32).reshape(
        expected_output_shape
    )
    if not all(
        np.isfinite(item).all()
        for item in (
            situ,
            route_activation,
            down_output,
            route_projection,
            prior_down_output,
        )
    ):
        raise ValueError("non-finite value in SITU/down-projection bridge")
    exact_bridge("P1.240 SITU output to P1.185 down input", situ, route_activation)
    exact_bridge(
        "P1.231 selected experts to P1.185 expert IDs", selected_ids, route_ids
    )
    exact_bridge(
        "P1.240 down projection to P1.185 route projection",
        down_output,
        route_projection,
    )
    exact_bridge(
        "P1.240 down projection to P1.234 expert output", down_output, prior_down_output
    )
    return {
        "tokens": TOKENS,
        "selected_experts_per_token": TOP_K,
        "situ_input_values": int(situ.size),
        "down_projection_values": int(down_output.size),
        "situ_to_iq4_nl_input_bitwise": True,
        "topk_expert_ids_bitwise": True,
        "down_output_to_iq4_nl_reference_bitwise": True,
        "down_output_to_p1_234_capture_bitwise": True,
    }


def validate(
    model: Path, p185_trace: Path, p231_trace: Path, p234_trace: Path, p240_trace: Path
) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    for path, expected, label in (
        (p185_trace, P185_SHA256, "P1.185"),
        (p231_trace, P231_SHA256, "P1.231"),
        (p234_trace, P234_SHA256, "P1.234"),
        (p240_trace, P240_SHA256, "P1.240"),
    ):
        if sha256(path) != expected:
            raise ValueError(f"{label} trace hash mismatch")

    p185_header, p185_records = parse_capture(p185_trace)
    if (
        p185_header.get("model_sha256") != MODEL_SHA256
        or p185_header.get("pinned_llama_cpp_revision") != SOURCE_REVISION
        or len(p185_records) != 45
    ):
        raise ValueError("P1.185 capture provenance or node coverage differs")
    p231_meta, p231_visits = parse_trace(
        p231_trace, "inkling-ffn-router-topk-capture-v1"
    )
    p234_meta, p234_visits = parse_weighted(
        p234_trace, "inkling-ffn-moe-weighted-capture-v1"
    )
    p240_meta, p240_visits = parse_trace(p240_trace, "inkling-ffn-situ-capture-v1")
    for metadata in (p231_meta, p234_meta, p240_meta):
        if metadata.get("source_revision") != SOURCE_REVISION or metadata.get(
            "prompt_token_count"
        ) != str(TOKENS):
            raise ValueError("reference capture source/prompt pin differs")
        if metadata.get("state_slots") != ",".join(SLOTS):
            raise ValueError("reference capture state slots differ")
    if any(
        set(visits) != set(SLOTS) for visits in (p231_visits, p234_visits, p240_visits)
    ):
        raise ValueError("reference capture visits differ")

    down_records = [
        record
        for record in p185_records
        if record.get("weight_name") == "blk.11.ffn_down_exps.weight"
    ]
    if len(down_records) != len(SLOTS):
        raise ValueError("P1.185 layer-11 down-projection record count differs")
    results = []
    matched_slots: set[str] = set()
    for record in down_records:
        if (
            record.get("weight_ggml_type_id") != "20"
            or record.get("input_width") != str(WIDTH)
            or record.get("output_width") != str(EMBEDDING)
            or record.get("expert_count") != "128"
            or record.get("selection_count") != str(TOP_K)
            or record.get("token_indices") != ",".join(map(str, range(TOKENS)))
        ):
            raise ValueError("P1.185 layer-11 IQ4_NL projection contract differs")
        activation = values(record["activation_hex"]).reshape(TOKENS, TOP_K, WIDTH)
        route_projection = values(record["projection_hex"]).reshape(
            TOKENS, TOP_K, EMBEDDING
        )
        route_ids = np.asarray(
            [int(item) for item in record["expert_ids"].split(",")], dtype=np.int32
        )
        slot_matches = [
            slot
            for slot in SLOTS
            if activation.tobytes()
            == p240_visits[slot]["roles"]["situ_output"]["values"].tobytes()
        ]
        if len(slot_matches) != 1:
            raise ValueError(
                "P1.185 route activation does not uniquely match a P1.240 visit"
            )
        slot = slot_matches[0]
        if slot in matched_slots:
            raise ValueError("duplicate P1.185-to-P1.240 state-slot match")
        matched_slots.add(slot)
        topk = p231_visits[slot]["roles"]["selected_experts"]["values"]
        situ = p240_visits[slot]["roles"]["situ_output"]["values"]
        down = p240_visits[slot]["roles"]["down_projection"]["values"]
        prior_down = p234_visits[slot]["roles"]["expert_outputs"]["values"]
        result = validate_visit(
            situ, activation, topk, route_ids, down, route_projection, prior_down
        )
        result["state_slot"] = int(slot)
        results.append(result)
    if matched_slots != set(SLOTS):
        raise ValueError("P1.185 layer-11 routes do not cover every P1.240 state slot")
    return {
        "task": "P1.242",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "p185_projection_trace_sha256": P185_SHA256,
        "reference": "cross-capture SITU inputs, selected IDs, IQ4_NL route outputs and expert outputs",
        "visits": sorted(results, key=lambda item: item["state_slot"]),
        "all_bridges_bitwise": True,
        "full_runtime_claim": False,
        "generation_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--p185-trace", type=Path, required=True)
    parser.add_argument("--p231-trace", type=Path, required=True)
    parser.add_argument("--p234-trace", type=Path, required=True)
    parser.add_argument("--p240-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(
        args.model, args.p185_trace, args.p231_trace, args.p234_trace, args.p240_trace
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS exact SITU, expert-ID and down-projection bridges at slots 11/29/41")


if __name__ == "__main__":
    main()
