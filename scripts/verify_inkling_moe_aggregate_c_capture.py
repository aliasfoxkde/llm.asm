#!/usr/bin/env python3
"""Validate C weighted MoE aggregation against layer-11 CPU captures."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_ffn_moe_aggregate_capture import (
    EMBEDDING,
    EXPERTS,
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOP_K,
    aggregate_ordered_experts,
    parse,
    parse_conv_input,
)
from verify_inkling_ffn_moe_weighted_capture import validate_product
from verify_inkling_ffn_router_topk_capture import parse as parse_topk

P237_SHA256 = "b5b81b53fea7b65ad2fe7ac3e0e707874b210bb92b39ca2a1adbbafeae6067cb"
P231_SHA256 = "550941e39181f1ce839f3a21b68580217b7531749c83d1a51406ed0c5298b2c0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_library(directory: Path) -> ctypes.CDLL:
    source = Path(__file__).resolve().parents[1] / "shared/inkling_moe_aggregate.c"
    library = directory / "libinkling_moe_aggregate.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-ffp-contract=off",
            "-fno-tree-vectorize",
            "-march=x86-64",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-shared",
            "-fPIC",
            str(source),
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
    )
    subprocess.run(
        [
            "python3",
            str(source.parents[1] / "scripts/audit_isa.py"),
            "--no-avx",
            str(library),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(library))
    fn = lib.inkling_moe_weighted_aggregate
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    fn.restype = ctypes.c_int
    return lib


def validate(aggregate_trace: Path, topk_trace: Path, conv_traces: list[Path]) -> dict:
    if sha256(aggregate_trace) != P237_SHA256 or sha256(topk_trace) != P231_SHA256:
        raise ValueError("P1.237/P1.231 trace hash mismatch")
    if len(conv_traces) != len(SLOTS):
        raise ValueError("expected three layer-11 recurrent convolution traces")
    meta, visits = parse(aggregate_trace, "inkling-ffn-moe-aggregate-capture-v1")
    topk_meta, topk_visits = parse_topk(topk_trace)
    for pin in (meta, topk_meta):
        if (
            pin.get("source_revision") != SOURCE_REVISION
            or pin.get("prompt_token_count") != "8"
        ):
            raise ValueError("capture source/prompt metadata mismatch")
    if meta.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("aggregate visit metadata mismatch")
    if set(topk_visits) != set(SLOTS):
        raise ValueError("top-k visit metadata mismatch")

    output = []
    with tempfile.TemporaryDirectory(prefix="p1-256-moe-aggregate-") as temp:
        lib = build_library(Path(temp))
        fn = lib.inkling_moe_weighted_aggregate
        for index, slot in enumerate(SLOTS):
            roles = visits[slot]["roles"]
            required = {
                "expert_outputs",
                "normalized_weights",
                "applied_weights",
                "weighted_expert_outputs",
                "ffn_moe_aggregated_output",
            }
            if set(roles) != required | {"ffn_post_conv_output"}:
                raise ValueError(f"unexpected aggregation roles at slot {slot}")
            expert = np.ascontiguousarray(
                roles["expert_outputs"]["values"], dtype=np.float32
            ).reshape(8, TOP_K, EMBEDDING)
            normalized = roles["normalized_weights"]["values"].reshape(8, TOP_K)
            weights = np.ascontiguousarray(
                roles["applied_weights"]["values"], dtype=np.float32
            ).reshape(8, TOP_K)
            weighted = roles["weighted_expert_outputs"]["values"].reshape(
                8, TOP_K, EMBEDDING
            )
            expected = roles["ffn_moe_aggregated_output"]["values"].reshape(
                8, EMBEDDING
            )
            selected = np.ascontiguousarray(
                topk_visits[slot]["roles"]["selected_experts"]["values"], dtype=np.int32
            ).reshape(8, TOP_K)
            validate_product(expert, normalized, weights, weighted)
            aggregate_ordered_experts(weighted, expected)
            if (
                selected.size != 8 * TOP_K
                or np.any(selected < 0)
                or np.any(selected >= EXPERTS)
            ):
                raise ValueError(f"invalid selected expert IDs at slot {slot}")
            actual = np.empty((8, EMBEDDING), dtype=np.float32)
            status = fn(
                expert.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                selected.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                8,
                TOP_K,
                EXPERTS,
                EMBEDDING,
                actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if status:
                raise ValueError(
                    f"C aggregate rejected captured data at slot {slot}: {status}"
                )
            if actual.tobytes() != expected.tobytes():
                errors = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
                raise AssertionError(
                    f"slot {slot}: C aggregate differs at {np.count_nonzero(actual != expected)} values; max {errors.max()}"
                )
            conv = parse_conv_input(conv_traces[index], int(slot))
            if actual.tobytes() != conv.tobytes():
                raise AssertionError(
                    f"slot {slot}: C aggregate does not match recurrent convolution input"
                )
            output.append(
                {
                    "state_slot": int(slot),
                    "tokens": 8,
                    "selected_routes": 64,
                    "output_values": int(actual.size),
                    "aggregate_bitwise_match": True,
                    "convolution_input_bitwise_match": True,
                    "selected_ids_sha256": hashlib.sha256(
                        selected.tobytes()
                    ).hexdigest(),
                }
            )
    return {
        "task": "P1.256",
        "model_sha256": MODEL_SHA256,
        "p231_trace_sha256": P231_SHA256,
        "p237_trace_sha256": P237_SHA256,
        "visits": output,
        "routes_validated": 192,
        "aggregate_values_validated": len(SLOTS) * 8 * EMBEDDING,
        "selection_order": "ascending top-k selection position (biased-score rank)",
        "full_runtime_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-trace", type=Path, required=True)
    parser.add_argument("--topk-trace", type=Path, required=True)
    parser.add_argument("--conv-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.aggregate_trace, args.topk_trace, args.conv_traces)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS P1.256 weighted C aggregation: {result['routes_validated']} routes, {result['aggregate_values_validated']} values, bitwise capture parity"
    )


if __name__ == "__main__":
    main()
