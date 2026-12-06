#!/usr/bin/env python3
"""Compose actual C IQ4_NL down projection with C MoE aggregation."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from verify_inkling_ffn_moe_aggregate_capture import (
    EMBEDDING,
    EXPERTS,
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOP_K,
    parse_conv_input,
)
from verify_inkling_ffn_moe_aggregate_capture import (
    parse as parse_aggregate,
)
from verify_inkling_ffn_router_topk_capture import parse as parse_topk
from verify_inkling_iq3_situ_iq4_down_composition import validate as validate_down

P237_SHA256 = "b5b81b53fea7b65ad2fe7ac3e0e707874b210bb92b39ca2a1adbbafeae6067cb"
P231_SHA256 = "550941e39181f1ce839f3a21b68580217b7531749c83d1a51406ed0c5298b2c0"
AGGREGATE_ATOL = 0.005


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_aggregate_library(directory: Path) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[1]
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
            str(root / "shared/inkling_moe_aggregate.c"),
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
    )
    subprocess.run(
        ["python3", str(root / "scripts/audit_isa.py"), "--no-avx", str(library)],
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


def validate(
    model: Path,
    gate_trace: Path,
    situ_trace: Path,
    down_trace: Path,
    aggregate_trace: Path,
    topk_trace: Path,
    conv_traces: list[Path],
    convolution_consumer: Callable[[str, np.ndarray, np.ndarray], dict] | None = None,
    activation_overrides: dict[str, np.ndarray] | None = None,
    route_ids_overrides: dict[str, np.ndarray] | None = None,
    normalized_route_weights_overrides: dict[str, np.ndarray] | None = None,
    router_weight_scale: float = 1.0,
) -> dict:
    if sha256(aggregate_trace) != P237_SHA256 or sha256(topk_trace) != P231_SHA256:
        raise ValueError("P1.237/P1.231 trace hash mismatch")
    if len(conv_traces) != len(SLOTS):
        raise ValueError("expected three recurrent convolution traces")
    agg_meta, agg_visits = parse_aggregate(
        aggregate_trace, "inkling-ffn-moe-aggregate-capture-v1"
    )
    topk_meta, topk_visits = parse_topk(topk_trace)
    for metadata in (agg_meta, topk_meta):
        if (
            metadata.get("source_revision") != SOURCE_REVISION
            or metadata.get("prompt_token_count") != "8"
        ):
            raise ValueError("pinned source/prompt metadata mismatch")
    if set(agg_visits) != set(SLOTS) or set(topk_visits) != set(SLOTS):
        raise ValueError("visit slots differ")

    with tempfile.TemporaryDirectory(prefix="p1-257-down-aggregate-") as temp:
        lib = build_aggregate_library(Path(temp))
        fn = lib.inkling_moe_weighted_aggregate
        results: dict[str, dict] = {}

        def consume(
            slot: str, expert_ids: np.ndarray, route_outputs: np.ndarray
        ) -> dict:
            roles = agg_visits[slot]["roles"]
            captured_weights = np.ascontiguousarray(
                roles["applied_weights"]["values"], dtype=np.float32
            ).reshape(8, TOP_K)
            weights = np.ascontiguousarray(
                normalized_route_weights_overrides[slot]
                if normalized_route_weights_overrides is not None else captured_weights,
                dtype=np.float32,
            ).reshape(8, TOP_K)
            if not np.isfinite(router_weight_scale) or router_weight_scale <= 0.0:
                raise ValueError("router weight scale must be finite and positive")
            if normalized_route_weights_overrides is not None:
                weights = np.ascontiguousarray(
                    weights * np.float32(router_weight_scale), dtype=np.float32
                )
            reference = roles["ffn_moe_aggregated_output"]["values"].reshape(
                8, EMBEDDING
            )
            captured_selected = np.ascontiguousarray(
                topk_visits[slot]["roles"]["selected_experts"]["values"], dtype=np.int32
            ).reshape(8, TOP_K)
            selected = np.ascontiguousarray(
                route_ids_overrides[slot] if route_ids_overrides is not None
                else captured_selected, dtype=np.int32,
            ).reshape(8, TOP_K)
            if selected.tobytes() != captured_selected.tobytes():
                raise ValueError(f"computed CPU top-k differs from reference at slot {slot}")
            if expert_ids.tobytes() != selected.tobytes():
                raise ValueError(f"P1.254/P1.231 expert IDs differ at slot {slot}")
            route_outputs = np.ascontiguousarray(route_outputs, dtype=np.float32)
            actual = np.empty((8, EMBEDDING), dtype=np.float32)
            status = fn(
                route_outputs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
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
                    f"C weighted aggregation rejected slot {slot}: {status}"
                )
            errors = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
            max_error = float(errors.max())
            rms_error = float(np.sqrt(np.mean(errors**2)))
            if max_error > AGGREGATE_ATOL:
                raise AssertionError(
                    f"slot {slot}: C aggregate error {max_error} > {AGGREGATE_ATOL}"
                )
            conv_input = parse_conv_input(conv_traces[SLOTS.index(slot)], int(slot))
            conv_errors = np.abs(
                actual.astype(np.float64)
                - conv_input.reshape(8, EMBEDDING).astype(np.float64)
            )
            if float(conv_errors.max()) > AGGREGATE_ATOL:
                raise AssertionError(
                    f"slot {slot}: C aggregate misses recurrent convolution input tolerance"
                )
            result = {
                "state_slot": int(slot),
                "active_routes": 64,
                "aggregate_values": int(actual.size),
                "aggregate_max_absolute_error": max_error,
                "aggregate_rms_error": rms_error,
                "conv_input_max_absolute_error": float(conv_errors.max()),
                "selection_order": "top-k position 0 through 7",
                "computed_normalized_weights_used": normalized_route_weights_overrides is not None,
                "max_abs_weight_error_vs_capture": float(np.max(np.abs(
                    weights.astype(np.float64) - captured_weights.astype(np.float64)
                ))),
            }
            if convolution_consumer is not None:
                captured_output = np.ascontiguousarray(
                    roles["ffn_post_conv_output"]["values"], dtype=np.float32
                ).reshape(8, EMBEDDING)
                result["convolution"] = convolution_consumer(
                    slot, actual, captured_output
                )
            results[slot] = result
            return result

        down_result = validate_down(
            model,
            gate_trace,
            situ_trace,
            down_trace,
            down_projection_consumer=consume,
            activation_overrides=activation_overrides,
            route_ids_overrides=route_ids_overrides,
        )
        return {
            "task": "P1.257",
            "model_sha256": MODEL_SHA256,
            "p237_trace_sha256": P237_SHA256,
            "p231_trace_sha256": P231_SHA256,
            "down_chain": down_result,
            "visits": [results[slot] for slot in SLOTS],
            "routes_validated": 192,
            "aggregate_values_validated": len(SLOTS) * 8 * EMBEDDING,
            "tolerance": AGGREGATE_ATOL,
            "recurrent_convolution_executed": False,
            "computed_route_ids_used": route_ids_overrides is not None,
            "computed_normalized_weights_used": normalized_route_weights_overrides is not None,
            "router_weight_scale": router_weight_scale,
            "full_runtime_claim": False,
            "performance_claim": False,
            "gpu_claim": False,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gate-up-trace", type=Path, required=True)
    parser.add_argument("--situ-trace", type=Path, required=True)
    parser.add_argument("--down-trace", type=Path, required=True)
    parser.add_argument("--aggregate-trace", type=Path, required=True)
    parser.add_argument("--topk-trace", type=Path, required=True)
    parser.add_argument("--conv-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(
        args.model,
        args.gate_up_trace,
        args.situ_trace,
        args.down_trace,
        args.aggregate_trace,
        args.topk_trace,
        args.conv_traces,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    maximum = max(row["aggregate_max_absolute_error"] for row in result["visits"])
    print(
        f"PASS P1.257 C down projection + weighted aggregation: {result['routes_validated']} routes, max aggregate error {maximum:.6g}"
    )


if __name__ == "__main__":
    main()
