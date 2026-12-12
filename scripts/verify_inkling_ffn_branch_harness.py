#!/usr/bin/env python3
"""Run a pinned FFN-input bridge through the complete validated C branch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from inkling_topk_runtime import InklingTopK
from verify_inkling_down_aggregate_convolution import validate as validate_chain
from verify_inkling_ffn_gate_up_input_capture import (
    MODEL_SHA256,
    P226_SHA256,
    SLOTS,
    SOURCE_REVISION,
)
from verify_inkling_ffn_gate_up_input_capture import (
    parse as parse_gate,
)
from verify_inkling_ffn_norm_weight_capture import parse as parse_norm
from verify_inkling_ffn_router_topk_capture import parse as parse_topk

P244_SHA256 = "3782a746e1859e10a48256199c18b310dd9eb85ed746cb4172d9409368227c71"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(
    model: Path,
    convolution_library: Path,
    normalized_trace: Path,
    gate_trace: Path,
    situ_trace: Path,
    down_trace: Path,
    aggregate_trace: Path,
    topk_trace: Path,
    convolution_traces: list[Path],
    normalized_overrides: dict[str, np.ndarray] | None = None,
    model_identity_verified: bool = False,
    compute_topk: bool = False,
    route_ids_overrides: dict[str, np.ndarray] | None = None,
    normalized_route_weights_overrides: dict[str, np.ndarray] | None = None,
    router_weight_scale: float = 1.0,
) -> dict:
    if not model_identity_verified and sha256(model) != MODEL_SHA256:
        raise ValueError("pinned model hash mismatch")
    if sha256(normalized_trace) != P226_SHA256 or sha256(gate_trace) != P244_SHA256:
        raise ValueError("P1.226/P1.244 input capture hash mismatch")
    norm_meta, norm_visits = parse_norm(normalized_trace, "inkling-ffn-norm-weight-capture-v1")
    gate_meta, gate_visits = parse_gate(gate_trace, "inkling-ffn-gate-up-input-capture-v1")
    for metadata in (norm_meta, gate_meta):
        if (
            metadata.get("source_revision") != SOURCE_REVISION
            or metadata.get("prompt_token_count") != "8"
        ):
            raise ValueError("input bridge source/prompt metadata mismatch")
        if metadata.get("state_slots") != ",".join(SLOTS):
            raise ValueError("input bridge state-slot metadata mismatch")
    if set(norm_visits) != set(SLOTS) or set(gate_visits) != set(SLOTS):
        raise ValueError("input bridge visits differ")
    bridge = []
    overrides = normalized_overrides or {}
    for slot in SLOTS:
        captured_normalized = norm_visits[slot]["roles"]["weighted_output"]["values"]
        actual = gate_visits[slot]["roles"]["gate_up_activation_input"]["values"]
        normalized = np.asarray(overrides.get(slot, captured_normalized), dtype=np.float32).reshape(
            -1
        )
        if (
            normalized.dtype != np.float32
            or actual.dtype != np.float32
            or normalized.tobytes() != actual.tobytes()
        ):
            raise ValueError(f"P1.226 normalized FFN activation differs at slot {slot}")
        bridge.append({"state_slot": int(slot), "values": int(actual.size), "bitwise_match": True})

    topk_meta = {}
    route_ids = None
    if compute_topk or route_ids_overrides is not None:
        topk_meta, topk_visits = parse_topk(topk_trace)
        if compute_topk:
            with InklingTopK(Path(__file__).resolve().parents[1]) as topk_kernel:
                route_ids = {
                    slot: topk_kernel.select(
                        topk_visits[slot]["roles"]["biased_scores"]["values"].reshape(8, 128), 8
                    )
                    for slot in SLOTS
                }
        for slot in SLOTS:
            captured_ids = topk_visits[slot]["roles"]["selected_experts"]["values"].reshape(8, 8)
            if route_ids is not None and route_ids[slot].tobytes() != captured_ids.tobytes():
                raise ValueError(f"computed CPU top-k differs from pinned IDs at slot {slot}")
        if route_ids_overrides is not None:
            route_ids = {
                slot: np.ascontiguousarray(route_ids_overrides[slot], dtype=np.int32).reshape(8, 8)
                for slot in SLOTS
            }
            for slot in SLOTS:
                captured_ids = topk_visits[slot]["roles"]["selected_experts"]["values"].reshape(
                    8, 8
                )
                if route_ids[slot].tobytes() != captured_ids.tobytes():
                    raise ValueError(
                        f"computed route override differs from pinned IDs at slot {slot}"
                    )

    chain = validate_chain(
        model,
        convolution_library,
        gate_trace,
        situ_trace,
        down_trace,
        aggregate_trace,
        topk_trace,
        convolution_traces,
        activation_overrides=overrides,
        route_ids_overrides=route_ids,
        normalized_route_weights_overrides=normalized_route_weights_overrides,
        router_weight_scale=router_weight_scale,
    )
    return {
        "task": "P1.306"
        if normalized_route_weights_overrides is not None
        else "P1.302"
        if route_ids_overrides is not None
        else "P1.261",
        "model_sha256": MODEL_SHA256,
        "p226_trace_sha256": P226_SHA256,
        "p244_trace_sha256": P244_SHA256,
        "input_bridge": bridge,
        "input_values_validated": sum(item["values"] for item in bridge),
        "operator_chain": chain,
        "output_bridge_and_convolution_validated": True,
        "host_ffn_branch_harness": True,
        "full_layer_graph_claim": False,
        "full_runtime_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
        "computed_router_topk_source_revision": topk_meta.get("source_revision")
        if compute_topk
        else None,
        "computed_router_topk_path": compute_topk,
        "computed_route_ids_override_used": route_ids_overrides is not None,
        "computed_normalized_route_weights_used": normalized_route_weights_overrides is not None,
        "computed_router_topk_visits": [
            {
                "state_slot": int(slot),
                "selected_ids": int(route_ids[slot].size),
                "matches_reference": True,
            }
            for slot in SLOTS
        ]
        if compute_topk or route_ids_overrides is not None
        else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--convolution-library", type=Path, required=True)
    parser.add_argument("--normalized-trace", type=Path, required=True)
    parser.add_argument("--gate-trace", type=Path, required=True)
    parser.add_argument("--situ-trace", type=Path, required=True)
    parser.add_argument("--down-trace", type=Path, required=True)
    parser.add_argument("--aggregate-trace", type=Path, required=True)
    parser.add_argument("--topk-trace", type=Path, required=True)
    parser.add_argument("--convolution-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(
        args.model,
        args.convolution_library,
        args.normalized_trace,
        args.gate_trace,
        args.situ_trace,
        args.down_trace,
        args.aggregate_trace,
        args.topk_trace,
        args.convolution_traces,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS pinned FFN branch harness: "
        f"{result['input_values_validated']} normalized inputs, "
        "192 routes, C convolution and captured ffn_out"
    )


if __name__ == "__main__":
    main()
