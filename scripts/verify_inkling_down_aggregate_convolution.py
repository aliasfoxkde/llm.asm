#!/usr/bin/env python3
"""Compose C expert down, weighted aggregation and recurrent convolution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from verify_inkling_c_down_weighted_aggregate import validate as validate_down_aggregate
from verify_inkling_conv_trace import verify as verify_convolution

CONV_TOLERANCE = 1e-4
CAPTURED_FFN_OUT_TOLERANCE = 0.005


def validate(
    model: Path,
    conv_library: Path,
    gate_trace: Path,
    situ_trace: Path,
    down_trace: Path,
    aggregate_trace: Path,
    topk_trace: Path,
    conv_traces: list[Path],
    activation_overrides: dict[str, np.ndarray] | None = None,
    route_ids_overrides: dict[str, np.ndarray] | None = None,
    normalized_route_weights_overrides: dict[str, np.ndarray] | None = None,
    router_weight_scale: float = 1.0,
) -> dict:
    results: dict[str, dict] = {}

    def run_convolution(
        slot: str, current: np.ndarray, captured_ffn_out: np.ndarray
    ) -> dict:
        trace = conv_traces[(11, 29, 41).index(int(slot))]
        result = verify_convolution(
            trace,
            model,
            conv_library,
            current_override=np.asarray(current, dtype=np.float32).reshape(-1).tolist(),
            comparison_tolerance=CONV_TOLERANCE,
            output_reference=np.asarray(captured_ffn_out, dtype=np.float32)
            .reshape(-1)
            .tolist(),
            output_reference_tolerance=CAPTURED_FFN_OUT_TOLERANCE,
        )
        results[slot] = result
        return {
            "state_slot": int(slot),
            "oracle_max_absolute_error": result[
                "scalar_vs_independent_reference_max_abs_error"
            ],
            "captured_ffn_out_max_absolute_error": result[
                "captured_ffn_out_max_abs_error"
            ],
            "tolerance": CONV_TOLERANCE,
            "updated_history_matches_composed_input_tail": result[
                "updated_history_matches_source_tail"
            ],
            "state_slice_and_other_slots_validated": result[
                "state_outside_selected_slice_unchanged"
            ]
            and result["nonselected_graph_state_slots_unchanged"],
            "bulk_chunk_reset_replay_exact": result["bulk_and_two_chunk_outputs_exact"]
            and result["reset_replay_outputs_exact"],
        }

    upstream = validate_down_aggregate(
        model,
        gate_trace,
        situ_trace,
        down_trace,
        aggregate_trace,
        topk_trace,
        conv_traces,
        convolution_consumer=run_convolution,
        activation_overrides=activation_overrides,
        route_ids_overrides=route_ids_overrides,
        normalized_route_weights_overrides=normalized_route_weights_overrides,
        router_weight_scale=router_weight_scale,
    )
    return {
        "task": "P1.258",
        "down_and_aggregation": upstream,
        "convolution_visits": [results[slot] for slot in ("11", "29", "41")],
        "convolution_max_absolute_error": max(
            item["scalar_vs_independent_reference_max_abs_error"]
            for item in results.values()
        ),
        "convolution_tolerance": CONV_TOLERANCE,
        "routes_validated": 192,
        "recurrent_convolution_executed": True,
        "full_runtime_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--conv-library", type=Path, required=True)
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
        args.conv_library,
        args.gate_up_trace,
        args.situ_trace,
        args.down_trace,
        args.aggregate_trace,
        args.topk_trace,
        args.conv_traces,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS P1.258 C down + aggregation + recurrent convolution: "
        f"{result['routes_validated']} routes, max convolution error "
        f"{result['convolution_max_absolute_error']:.6g}"
    )


if __name__ == "__main__":
    main()
