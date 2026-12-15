#!/usr/bin/env python3
"""Validate model-backed merged gate/up views and Inkling2 SITU activation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_topk_capture import parse
from verify_inkling_ffn_router_weight_norm_capture import MODEL_SHA256, SOURCE_REVISION

SLOTS = ("11", "29", "41")
TOKENS = 8
EXPERTS = 8
GATE_UP_WIDTH = 1152
BETA = np.float32(4.0)
LINEAR_BETA = np.float32(25.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def situations(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    gate = np.asarray(gate, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    gate_scaled = (gate * np.float32(1.0 / BETA)).astype(np.float32)
    gate_tanh = np.tanh(gate_scaled).astype(np.float32)
    gate_bounded = (gate_tanh * BETA).astype(np.float32)
    gate_sigmoid = (np.float32(1.0) / (np.float32(1.0) + np.exp(-gate).astype(np.float32))).astype(
        np.float32
    )
    gate_activation = (gate_bounded * gate_sigmoid).astype(np.float32)
    up_scaled = (up * np.float32(1.0 / LINEAR_BETA)).astype(np.float32)
    up_tanh = np.tanh(up_scaled).astype(np.float32)
    up_bounded = (up_tanh * LINEAR_BETA).astype(np.float32)
    return np.asarray((gate_activation * up_bounded).astype(np.float32))


def _max_error(expected: np.ndarray, actual: np.ndarray) -> float:
    return float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64))))


def validate_visit(slot: str, roles: dict[str, dict]) -> dict:
    expected = {"merged_gate_up", "gate_view", "up_view", "situ_output", "down_projection"}
    if set(roles) != expected:
        raise ValueError(f"SITU capture roles differ at slot {slot}: {sorted(roles)}")
    contracts = {
        "merged_gate_up": (
            f"ffn_moe_gate_up-{slot}",
            "MUL_MAT_ID",
            "2304,8,8,1",
            2304 * TOKENS * EXPERTS,
        ),
        "gate_view": (
            f"ffn_moe_gate-{slot}",
            "VIEW",
            "1152,8,8,1",
            GATE_UP_WIDTH * TOKENS * EXPERTS,
        ),
        "up_view": (f"ffn_moe_up-{slot}", "VIEW", "1152,8,8,1", GATE_UP_WIDTH * TOKENS * EXPERTS),
        "situ_output": (
            f"ffn_moe_situ-{slot}",
            "MUL",
            "1152,8,8,1",
            GATE_UP_WIDTH * TOKENS * EXPERTS,
        ),
        "down_projection": (
            f"ffn_moe_down-{slot}",
            "MUL_MAT_ID",
            "2304,8,8,1",
            2304 * TOKENS * EXPERTS,
        ),
    }
    values: dict[str, np.ndarray] = {}
    for role, (name, op, shape, count) in contracts.items():
        record = roles[role]
        meta = record["meta"]
        actual = (meta.get("node_name"), meta.get("op"), meta.get("type"), meta.get("shape"))
        if actual != (name, op, "f32", shape):
            raise ValueError(f"{role} graph contract differs at slot {slot}: {actual}")
        array = record["values"]
        if array is None or array.size != count or not np.isfinite(array).all():
            raise ValueError(f"{role} values missing, malformed or non-finite at slot {slot}")
        values[role] = array

    merged = values["merged_gate_up"].reshape(TOKENS, EXPERTS, 2 * GATE_UP_WIDTH)
    expected_gate = merged[:, :, :GATE_UP_WIDTH].reshape(-1)
    expected_up = merged[:, :, GATE_UP_WIDTH:].reshape(-1)
    gate, up = values["gate_view"], values["up_view"]
    if gate.tobytes() != expected_gate.tobytes() or up.tobytes() != expected_up.tobytes():
        raise AssertionError(f"merged projection split views differ at slot {slot}")

    expected_situ = situations(gate, up)
    actual_situ = values["situ_output"]
    error = _max_error(expected_situ, actual_situ)
    tolerance = 2e-6
    if error > tolerance:
        raise AssertionError(
            f"SITU arithmetic differs at slot {slot}: max error {error} > {tolerance}"
        )
    return {
        "state_slot": int(slot),
        "tokens": TOKENS,
        "selected_experts": EXPERTS,
        "gate_up_projection_values": int(values["merged_gate_up"].size),
        "activation_values": int(actual_situ.size),
        "merged_gate_up_split_bitwise": True,
        "situ_beta": float(BETA),
        "situ_linear_beta": float(LINEAR_BETA),
        "situ_formula_max_abs_error": error,
        "situ_formula_tolerance": tolerance,
        "down_projection_values": int(values["down_projection"].size),
        "capture_source_graph_ancestry": (
            "checked by C++ capture against gate/up views and SITU output"
        ),
    }


def validate(model: Path, trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-situ-capture-v1")
    if metadata.get("source_revision") != SOURCE_REVISION or metadata.get(
        "prompt_token_count"
    ) != str(TOKENS):
        raise ValueError("pinned source or prompt contract differs")
    if metadata.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("SITU visit slots differ")
    if metadata.get("expert_ffn_width") != str(GATE_UP_WIDTH) or metadata.get("top_k") != str(
        EXPERTS
    ):
        raise ValueError("SITU dimensions differ")
    if float(metadata.get("situ_beta", "nan")) != float(BETA) or float(
        metadata.get("situ_linear_beta", "nan")
    ) != float(LINEAR_BETA):
        raise ValueError("SITU model metadata values differ")
    results = [validate_visit(slot, visits[slot]["roles"]) for slot in SLOTS]
    return {
        "task": "P1.240",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": (
            "pinned upstream model callback tensors and independent staged F32 SITU arithmetic"
        ),
        "visits": results,
        "full_runtime_claim": False,
        "generation_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS merged gate/up split and SITU activation at slots 11/29/41")


if __name__ == "__main__":
    main()
