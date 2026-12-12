#!/usr/bin/env python3
"""Measure state-mix-to-norm drift against pinned Inkling CPU captures."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from test_inkling_state_mix_c import EMBEDDING, STATES, TOKENS, ptr
from verify_inkling_ffn_multivisit_mix import parse as parse_mix
from verify_inkling_ffn_norm_capture import parse as parse_norm
from verify_inkling_ffn_norm_weight_capture import parse as parse_weight


def run(trace: Path, norm_trace: Path, weight_trace: Path) -> dict:
    _, visits = parse_mix(trace, "inkling-ffn-control-capture-v2")
    _, norms = parse_norm(norm_trace, "inkling-ffn-norm-capture-v1")
    _, weights = parse_weight(weight_trace, "inkling-ffn-norm-weight-capture-v1")
    root = Path(__file__).resolve().parents[1]
    rows = []
    with tempfile.TemporaryDirectory(prefix="p1-275-state-mix-chain-") as directory:
        library_path = Path(directory) / "libinkling_chain.so"
        flags = [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-fno-tree-vectorize",
            "-march=x86-64",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-fPIC",
            "-shared",
        ]
        subprocess.run(
            [
                *flags,
                str(root / "shared/inkling_state_mix.c"),
                str(root / "shared/inkling_control.c"),
                str(root / "shared/inkling_norm.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        subprocess.run(
            ["python3", str(root / "scripts/audit_isa.py"), "--no-avx", str(library_path)],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        fptr = ctypes.POINTER(ctypes.c_float)
        mix = library.inkling_state_mix_apply
        mix.argtypes = [
            fptr,
            fptr,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            fptr,
            fptr,
            fptr,
        ]
        control = library.inkling_control_apply
        control.argtypes = [fptr, fptr, fptr, fptr, ctypes.c_uint64, fptr]
        rms = library.inkling_rms_norm_apply
        rms.argtypes = [fptr, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, fptr]
        apply_weight = library.inkling_norm_weight_apply
        apply_weight.argtypes = [fptr, fptr, ctypes.c_uint64, ctypes.c_uint64, fptr]
        for slot in ("29", "41"):
            visit = visits[slot]
            count = TOKENS * EMBEDDING
            scores = np.empty(TOKENS * STATES, dtype=np.float32)
            probabilities = np.empty_like(scores)
            mixed = np.empty(count, dtype=np.float32)
            if mix(
                ptr(visit["normalized_state_stack"]["values"]),
                ptr(visit["query"]["values"]),
                TOKENS,
                STATES,
                EMBEDDING,
                ptr(scores),
                ptr(probabilities),
                ptr(mixed),
            ):
                raise ValueError(f"state mix rejected slot {slot}")
            controlled = np.empty_like(mixed)
            if control(
                ptr(mixed),
                ptr(visit["forget_gate"]["values"]),
                ptr(visit["gain_gate"]["values"]),
                ptr(visit["message"]["values"]),
                count,
                ptr(controlled),
            ):
                raise ValueError(f"controller rejected slot {slot}")
            normalized = np.empty_like(mixed)
            if rms(ptr(controlled), TOKENS, EMBEDDING, np.float32(1e-6), ptr(normalized)):
                raise ValueError(f"RMS rejected slot {slot}")
            weighted = np.empty_like(mixed)
            norm_weight = weights[slot]["roles"]["norm_weight"]["values"]
            if apply_weight(ptr(normalized), ptr(norm_weight), count, EMBEDDING, ptr(weighted)):
                raise ValueError(f"norm weighting rejected slot {slot}")
            references = {
                "mix": visit["mix_output"]["values"],
                "control": visit["control_output"]["values"],
                "rms": norms[slot]["roles"]["norm_output"]["values"],
                "weighted": weights[slot]["roles"]["weighted_output"]["values"],
            }
            actual = {"mix": mixed, "control": controlled, "rms": normalized, "weighted": weighted}
            metrics = {}
            for name, values in actual.items():
                reference = references[name]
                metrics[name] = {
                    "byte_equal": values.tobytes() == reference.tobytes(),
                    "max_abs_error": float(
                        np.max(np.abs(values.astype(np.float64) - reference.astype(np.float64)))
                    ),
                }
            rows.append({"state_slot": int(slot), "stages": metrics})
    return {
        "task": "P1.275",
        "visits": rows,
        "strict_projection_input_gate": "blocked: weighted activations are not byte-identical to pinned capture",
        "full_ffn_branch_invoked": False,
        "tolerances_changed": False,
        "full_runtime_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--norm-trace", type=Path, required=True)
    parser.add_argument("--weight-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.trace, args.norm_trace, args.weight_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["visits"]:
        print(row["state_slot"], json.dumps(row["stages"], sort_keys=True))
    print("BLOCKED at strict bytewise FFN projection-input parity; no tolerance was relaxed")


if __name__ == "__main__":
    main()
