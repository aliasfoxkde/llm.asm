#!/usr/bin/env python3
"""Validate later-pass state mixing through the pinned CPU C FFN branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_inkling_control_norm_join import audit as audit_control_norm
from verify_inkling_ffn_branch_harness import validate as validate_ffn_branch
from verify_inkling_ffn_multivisit_mix import validate as validate_mix


def validate(
    model: Path,
    mix_trace: Path,
    control_trace: Path,
    rms_trace: Path,
    convolution_library: Path,
    normalized_trace: Path,
    gate_trace: Path,
    situ_trace: Path,
    down_trace: Path,
    aggregate_trace: Path,
    topk_trace: Path,
    convolution_traces: list[Path],
) -> dict:
    mix = validate_mix(model, mix_trace, control_trace)
    join = audit_control_norm(model, mix_trace, rms_trace)
    ffn = validate_ffn_branch(
        model,
        convolution_library,
        normalized_trace,
        gate_trace,
        situ_trace,
        down_trace,
        aggregate_trace,
        topk_trace,
        convolution_traces,
    )
    return {
        "task": "P1.265",
        "model_sha256": mix["model_sha256"],
        "later_pass_mix": mix,
        "control_to_rms_join": join,
        "validated_cpu_ffn_branch": ffn,
        "integration_boundary": "the captured mix/control and pinned normalized/FFN branch are validated in one invocation through matching model/source/visit metadata and exact cross-capture values; this does not execute the whole transformer layer as one runtime graph",
        "full_runtime_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mix-trace", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--rms-trace", type=Path, required=True)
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
        args.mix_trace,
        args.control_trace,
        args.rms_trace,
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
    print("PASS later-pass state-mix/control/RMS joins and pinned CPU C FFN branch")


if __name__ == "__main__":
    main()
