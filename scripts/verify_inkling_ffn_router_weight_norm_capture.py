#!/usr/bin/env python3
"""Validate selected router-weight sum, epsilon denominator and normalization."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_topk_capture import parse
from verify_inkling_ffn_router_weights_capture import MODEL_SHA256, SOURCE_REVISION

SLOTS = ("11", "29", "41")
TOP_K = 8
EPSILON = 1e-20
SUM_TOLERANCE = 2e-6
NORMALIZED_TOLERANCE = 2e-6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_normalization(
    weights: np.ndarray,
    sums: np.ndarray,
    denominators: np.ndarray,
    normalized: np.ndarray,
    epsilon: float = EPSILON,
) -> dict:
    weights = np.asarray(weights, dtype=np.float32).reshape(8, TOP_K)
    sums = np.asarray(sums, dtype=np.float32).reshape(8)
    denominators = np.asarray(denominators, dtype=np.float32).reshape(8)
    normalized = np.asarray(normalized, dtype=np.float32).reshape(8, TOP_K)
    if not all(np.isfinite(values).all() for values in (weights, sums, denominators, normalized)):
        raise ValueError("normalization trace contains non-finite values")
    if not np.isclose(epsilon, EPSILON, rtol=0, atol=0):
        raise ValueError("model epsilon differs")
    expected_sum = np.sum(weights.astype(np.float64), axis=1, dtype=np.float64)
    sum_error = float(np.max(np.abs(sums.astype(np.float64) - expected_sum)))
    if sum_error > SUM_TOLERANCE:
        raise AssertionError(f"router row sums differ from independent F64 sum: {sum_error}")
    expected_denominator = (sums.astype(np.float64) + epsilon).astype(np.float32)
    denominator_error = float(
        np.max(np.abs(denominators.astype(np.float64) - expected_denominator.astype(np.float64)))
    )
    if denominator_error > 1e-7:
        raise AssertionError(f"epsilon-adjusted denominator differs: {denominator_error}")
    expected_normalized = (
        weights.astype(np.float64) / denominators.astype(np.float64)[:, None]
    ).astype(np.float32)
    normalized_error = float(
        np.max(np.abs(normalized.astype(np.float64) - expected_normalized.astype(np.float64)))
    )
    if normalized_error > NORMALIZED_TOLERANCE:
        raise AssertionError(f"normalized router weights differ: {normalized_error}")
    return {
        "selected_weight_values": int(weights.size),
        "sum_values": int(sums.size),
        "max_abs_sum_error_vs_f64": sum_error,
        "max_abs_denominator_error_vs_f32_sum_plus_epsilon": denominator_error,
        "max_abs_normalized_error_vs_f64_division": normalized_error,
        "epsilon": epsilon,
        "sum_tolerance": SUM_TOLERANCE,
        "normalized_tolerance": NORMALIZED_TOLERANCE,
    }


def validate(model: Path, trace: Path, gathered_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-router-weight-norm-capture-v1")
    gathered_metadata, gathered_visits = parse(
        gathered_trace, "inkling-ffn-router-weights-capture-v1"
    )
    for pin in (metadata, gathered_metadata):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get("prompt_token_count") != "8":
            raise ValueError("source/prompt pin mismatch")
    if (
        metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
        or set(gathered_visits) != set(SLOTS)
    ):
        raise ValueError("weight normalization visit slots differ")
    results = []
    for slot in SLOTS:
        visit = visits[slot]
        if visit["meta"].get("epsilon") != "1e-20":
            raise ValueError(f"model epsilon differs at slot {slot}")
        if set(visit["roles"]) != {
            "selected_weights",
            "weight_sum",
            "weight_denominator",
            "normalized_weights",
        }:
            raise ValueError(f"weight normalization roles differ at slot {slot}")
        weights = visit["roles"]["selected_weights"]
        sums = visit["roles"]["weight_sum"]
        denominator = visit["roles"]["weight_denominator"]
        normalized = visit["roles"]["normalized_weights"]
        contracts = {
            "selected_weights": ("ffn_moe_weights-" + slot, "GET_ROWS", "f32", "1,8,8,1"),
            "weight_sum": ("ffn_moe_weights_sum-" + slot, "SUM_ROWS", "f32", "1,8,1,1"),
            "weight_denominator": (
                "ffn_moe_weights_sum_clamped-" + slot,
                "SCALE",
                "f32",
                "1,8,1,1",
            ),
            "normalized_weights": ("ffn_moe_weights_norm-" + slot, "DIV", "f32", "8,8,1,1"),
        }
        for name, record in visit["roles"].items():
            actual = (
                record["meta"].get("node_name"),
                record["meta"].get("op"),
                record["meta"].get("type"),
                record["meta"].get("shape"),
            )
            if actual != contracts[name]:
                raise ValueError(f"{name} contract differs at slot {slot}: {actual}")
            if record["values"] is None:
                raise ValueError(f"{name} values missing at slot {slot}")
        prior_weights = gathered_visits[slot]["roles"]["gathered_weights"]["values"]
        if weights["values"].tobytes() != prior_weights.tobytes():
            raise ValueError(f"P1.232 gathered weights differ at slot {slot}")
        result = validate_normalization(
            weights["values"], sums["values"], denominator["values"], normalized["values"]
        )
        result["state_slot"] = int(slot)
        results.append(result)
    return {
        "task": "P1.233",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "F64 row-sum and division checks over captured upstream F32 selected weights",
        "visits": results,
        "expert_ffn_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--gathered-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.gathered_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS router weight normalization at slots 11/29/41")


if __name__ == "__main__":
    main()
