#!/usr/bin/env python3
"""Validate indexed router-weight gathering from selected expert IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_probs_capture import parse as parse_probs
from verify_inkling_ffn_router_topk_capture import parse

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SLOTS = ("11", "29", "41")
EXPERTS = 128
TOP_K = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_gather(probabilities: np.ndarray, selected: np.ndarray, actual: np.ndarray) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float32).reshape(8, EXPERTS)
    selected = np.asarray(selected, dtype=np.int32).reshape(8, TOP_K)
    actual = np.asarray(actual, dtype=np.float32).reshape(8, TOP_K)
    if not np.isfinite(probabilities).all() or not np.isfinite(actual).all():
        raise ValueError("router gather input/output contains non-finite values")
    if ((selected < 0) | (selected >= EXPERTS)).any():
        raise ValueError("selected expert index is out of range")
    expected = np.take_along_axis(probabilities, selected, axis=1)
    if actual.tobytes() != expected.tobytes():
        mismatch = int(np.count_nonzero(actual != expected))
        raise AssertionError(
            f"router GET_ROWS values differ from indexed probabilities at {mismatch} positions"
        )
    return {
        "tokens": 8,
        "experts": EXPERTS,
        "selected_experts_per_token": TOP_K,
        "gathered_values": int(actual.size),
        "bitwise_equal_to_indexed_probabilities": True,
    }


def validate(model: Path, trace: Path, probs_trace: Path, topk_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-router-weights-capture-v1")
    probs_meta, probs_visits = parse_probs(probs_trace, "inkling-ffn-router-probs-capture-v1")
    topk_meta, topk_visits = parse(topk_trace)
    for pin in (metadata, probs_meta, topk_meta):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get("prompt_token_count") != "8":
            raise ValueError("source/prompt pin mismatch")
    if metadata.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("router-weight visit slots differ")
    if metadata.get("expert_count") != str(EXPERTS) or metadata.get("top_k") != str(TOP_K):
        raise ValueError("expert count or top-k pin differs")
    results = []
    for slot in SLOTS:
        visit = visits[slot]
        if set(visit["roles"]) != {"router_probabilities", "selected_experts", "gathered_weights"}:
            raise ValueError(f"router-weight roles differ at slot {slot}")
        probs = visit["roles"]["router_probabilities"]
        selected = visit["roles"]["selected_experts"]
        weights = visit["roles"]["gathered_weights"]
        if (
            probs["meta"].get("node_name"),
            probs["meta"].get("type"),
            probs["meta"].get("shape"),
        ) != (f"ffn_moe_probs-{slot}", "f32", "128,8,1,1"):
            raise ValueError(f"router probability contract differs at slot {slot}")
        if (
            selected["meta"].get("node_name"),
            selected["meta"].get("type"),
            selected["meta"].get("shape"),
        ) != (f"ffn_moe_topk-{slot}", "i32", "8,8,1,1"):
            raise ValueError(f"selected expert contract differs at slot {slot}")
        if (
            weights["meta"].get("node_name"),
            weights["meta"].get("op"),
            weights["meta"].get("type"),
            weights["meta"].get("shape"),
        ) != (f"ffn_moe_weights-{slot}", "GET_ROWS", "f32", "1,8,8,1"):
            raise ValueError(f"gathered weight contract differs at slot {slot}")
        if probs["values"] is None or selected["values"] is None or weights["values"] is None:
            raise ValueError(f"router gather values missing at slot {slot}")
        if (
            probs["values"].tobytes()
            != probs_visits[slot]["roles"]["router_probabilities"]["values"].tobytes()
        ):
            raise ValueError(f"P1.229 probability bridge differs at slot {slot}")
        if (
            selected["values"].tobytes()
            != topk_visits[slot]["roles"]["selected_experts"]["values"].tobytes()
        ):
            raise ValueError(f"P1.231 selected-ID bridge differs at slot {slot}")
        result = validate_gather(probs["values"], selected["values"], weights["values"])
        result["state_slot"] = int(slot)
        result["graph_ancestry"] = "GET_ROWS(probabilities, selected_expert_ids)"
        results.append(result)
    return {
        "task": "P1.232",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "captured F32 router probabilities gathered at captured top-k expert indices",
        "visits": results,
        "weight_normalization_validated": False,
        "expert_ffn_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--probabilities-trace", type=Path, required=True)
    parser.add_argument("--topk-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.probabilities_trace, args.topk_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS router weight gather at slots 11/29/41")


if __name__ == "__main__":
    main()
