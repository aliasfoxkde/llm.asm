#!/usr/bin/env python3
"""Validate model-backed weighted MoE through the checked FFN convolution operator."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from verify_inkling_conv_trace import parse_trace, values
from verify_inkling_conv_trace import verify as verify_static_conv
from verify_inkling_ffn_moe_aggregate_capture import SLOTS
from verify_inkling_ffn_moe_aggregate_capture import validate as validate_aggregate
from verify_inkling_ffn_router_topk_capture import parse


def validate_ffn_output(
    current: np.ndarray, convolution: np.ndarray, actual: np.ndarray, history_len: int
) -> dict:
    current = np.asarray(current, dtype=np.float32).reshape(-1)
    convolution = np.asarray(convolution, dtype=np.float32).reshape(-1)
    actual = np.asarray(actual, dtype=np.float32).reshape(-1)
    if (
        history_len <= 0
        or current.size == 0
        or current.size != convolution.size
        or current.size != actual.size
    ):
        raise ValueError("FFN convolution composition dimensions differ")
    if not all(np.isfinite(item).all() for item in (current, convolution, actual)):
        raise ValueError("FFN convolution composition contains non-finite values")
    scale = np.float32(1.0 / math.sqrt(history_len + 2))
    expected = np.multiply(np.add(current, convolution, dtype=np.float32), scale, dtype=np.float32)
    if expected.tobytes() != actual.tobytes():
        mismatch = int(np.count_nonzero(expected != actual))
        max_error = float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64))))
        raise AssertionError(
            f"FFN residual/scale output differs at {mismatch} values; max error={max_error}"
        )
    return {
        "ffn_output_values": int(actual.size),
        "residual_scale_bitwise_match": True,
        "scale": float(scale),
    }


def validate(
    model: Path,
    library: Path,
    aggregate_trace: Path,
    normalized_trace: Path,
    conv_traces: list[Path],
) -> dict:
    aggregate_result = validate_aggregate(model, aggregate_trace, normalized_trace, conv_traces)
    _, visits = parse(aggregate_trace, "inkling-ffn-moe-aggregate-capture-v1")
    results = []
    for slot, trace in zip(SLOTS, conv_traces, strict=True):
        conv_record = parse_trace(trace)
        operator_result = verify_static_conv(trace, model, library)
        upstream_output = visits[slot]["roles"]["ffn_post_conv_output"]["values"]
        composition = validate_ffn_output(
            values(conv_record, "current_hex"),
            values(conv_record, "convolution_hex"),
            upstream_output,
            int(conv_record["history_len"]),
        )
        results.append(
            {
                "state_slot": int(slot),
                "operator_max_abs_error": operator_result[
                    "scalar_vs_upstream_convolution_residual_max_abs_error"
                ],
                "operator": operator_result,
                "composition": composition,
            }
        )
    return {
        "task": "P1.238",
        "model_sha256": aggregate_result["model_sha256"],
        "source_revision": aggregate_result["source_revision"],
        "input_aggregation_bitwise_validated": True,
        "static_ffn_convolution_and_residual_bitwise_validated": True,
        "visits": results,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--aggregate-trace", type=Path, required=True)
    parser.add_argument("--normalized-trace", type=Path, required=True)
    parser.add_argument("--conv-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(
        args.model, args.library, args.aggregate_trace, args.normalized_trace, args.conv_traces
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS model-backed weighted MoE through FFN convolution at slots 11/29/41")


if __name__ == "__main__":
    main()
