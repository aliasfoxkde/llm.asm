#!/usr/bin/env python3
"""Test the baseline-safe C state-mix operator against pinned visits."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_ffn_multivisit_mix import parse

TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
EMBEDDING = 2304
STATES = 3
TOKENS = 8


def ptr(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def build(directory: Path, force_scalar: bool = False) -> ctypes.CDLL:
    directory.mkdir(parents=True, exist_ok=True)
    suffix = "scalar" if force_scalar else "dispatch"
    library_path = directory / f"libinkling_state_mix_{suffix}.so"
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
    ]
    if force_scalar:
        flags.append("-DINKLING_FORCE_SCALAR")
    subprocess.run(
        [
            *flags,
            "-fPIC",
            "-shared",
            "shared/inkling_state_mix.c",
            "shared/inkling_state_mix_avx2.c",
            "shared/inkling_control.c",
            "-lm",
            "-o",
            str(library_path),
        ],
        check=True,
    )
    obj = directory / "inkling_state_mix.o"
    subprocess.run([*flags, "-c", "shared/inkling_state_mix.c", "-o", str(obj)], check=True)
    disassembly = subprocess.run(
        ["objdump", "-d", str(obj)], check=True, capture_output=True, text=True
    ).stdout
    if any(re.search(r"\t(v[a-z0-9]+)\s", line) for line in disassembly.splitlines()):
        raise AssertionError("AVX/VEX instruction found in state-mix object")
    avx_object = directory / "inkling_state_mix_avx2.o"
    subprocess.run(
        [*flags, "-c", "shared/inkling_state_mix_avx2.c", "-o", str(avx_object)], check=True
    )
    avx_disassembly = subprocess.run(
        ["objdump", "-d", str(avx_object)], check=True, capture_output=True, text=True
    ).stdout
    if not re.search(r"\tvfmadd[0-9a-z]*\s", avx_disassembly):
        raise AssertionError("AVX2/FMA state-mix dot object lacks the expected fused multiply-add")
    library = ctypes.CDLL(str(library_path))
    function = library.inkling_state_mix_apply
    fptr = ctypes.POINTER(ctypes.c_float)
    function.argtypes = [
        fptr,
        fptr,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        fptr,
        fptr,
        fptr,
    ]
    function.restype = ctypes.c_int
    library.inkling_state_mix_avx2_available.restype = ctypes.c_int
    control = library.inkling_control_apply
    control.argtypes = [fptr, fptr, fptr, fptr, ctypes.c_uint64, fptr]
    control.restype = ctypes.c_int
    return library


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.trace.read_bytes()).hexdigest() != TRACE_SHA256:
        raise ValueError("P1.263 trace hash mismatch")
    metadata, visits = parse(args.trace, "inkling-ffn-control-capture-v2")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != str(TOKENS)
        or metadata.get("state_slots") != "29,41"
        or set(visits) != {"29", "41"}
    ):
        raise ValueError("capture source, prompt, or visit metadata mismatch")

    with tempfile.TemporaryDirectory(prefix="inkling-state-mix-") as temp:
        library = build(Path(temp) / "dispatch")
        scalar_library = build(Path(temp) / "scalar", force_scalar=True)
        function = library.inkling_state_mix_apply
        scalar_function = scalar_library.inkling_state_mix_apply
        fptr = ctypes.POINTER(ctypes.c_float)
        scalar_function.argtypes = [
            fptr,
            fptr,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            fptr,
            fptr,
            fptr,
        ]
        scalar_function.restype = ctypes.c_int
        avx2_available = bool(library.inkling_state_mix_avx2_available())
        control = library.inkling_control_apply
        probabilities_checked = 0
        mix_checked = 0
        controller_max_error = 0.0
        visit_results = []
        for slot in ("29", "41"):
            visit = visits[slot]
            stack = visit["normalized_state_stack"]["values"].copy()
            query = visit["query"]["values"].copy()
            expected_probabilities = visit["probabilities"]["values"]
            expected_mix = visit["mix_output"]["values"]
            scores = np.full(TOKENS * STATES, np.float32(31.0), dtype=np.float32)
            probabilities = scores.copy()
            mixed = np.full(TOKENS * EMBEDDING, np.float32(31.0), dtype=np.float32)
            status = function(
                ptr(stack),
                ptr(query),
                TOKENS,
                STATES,
                EMBEDDING,
                ptr(scores),
                ptr(probabilities),
                ptr(mixed),
            )
            if status != 0:
                raise AssertionError(f"state-mix C API rejected slot {slot}: {status}")

            states = stack.reshape(TOKENS, STATES, EMBEDDING).astype(np.float64)
            query64 = query.astype(np.float64)
            scaled_scores = np.einsum("tse,e->ts", states, query64) / math.sqrt(EMBEDDING)
            scalar_scores = np.empty((TOKENS, STATES), dtype=np.float32)
            scalar_mix = np.empty((TOKENS, EMBEDDING), dtype=np.float32)
            stack_f32 = stack.reshape(TOKENS, STATES, EMBEDDING)
            query_f32 = query.reshape(EMBEDDING)
            for token in range(TOKENS):
                for state in range(STATES):
                    dot = sum(
                        float(np.float32(stack_f32[token, state, lane] * query_f32[lane]))
                        for lane in range(EMBEDDING)
                    )
                    scalar_scores[token, state] = np.float32(
                        np.float32(dot) * np.float32(1.0 / math.sqrt(EMBEDDING))
                    )
                for lane in range(EMBEDDING):
                    dot = sum(
                        float(
                            np.float32(
                                probabilities[token * STATES + state]
                                * stack_f32[token, state, lane]
                            )
                        )
                        for state in range(STATES)
                    )
                    scalar_mix[token, lane] = np.float32(dot)
            exponentials = np.exp(scaled_scores - np.max(scaled_scores, axis=1, keepdims=True))
            probability_reference = exponentials / np.sum(exponentials, axis=1, keepdims=True)
            mix_reference = np.einsum("ts,tse->te", probability_reference, states)
            probability_error = float(
                np.max(
                    np.abs(
                        probabilities.reshape(TOKENS, STATES).astype(np.float64)
                        - probability_reference
                    )
                )
            )
            capture_probability_error = float(
                np.max(
                    np.abs(
                        probabilities.astype(np.float64) - expected_probabilities.astype(np.float64)
                    )
                )
            )
            mix_error = float(
                np.max(np.abs(mixed.reshape(TOKENS, EMBEDDING).astype(np.float64) - mix_reference))
            )
            capture_mix_error = float(
                np.max(np.abs(mixed.astype(np.float64) - expected_mix.astype(np.float64)))
            )
            if probability_error > 2e-6 or capture_probability_error > 2e-6:
                raise AssertionError(
                    f"probability mismatch at slot {slot}: ref={probability_error}, capture={capture_probability_error}"
                )
            if mix_error > 2e-4 or capture_mix_error > 2e-4:
                raise AssertionError(
                    f"mix mismatch at slot {slot}: ref={mix_error}, capture={capture_mix_error}"
                )
            if float(np.max(np.abs(scores.astype(np.float64) - scaled_scores.reshape(-1)))) > 2e-4:
                raise AssertionError(f"scaled score mismatch at slot {slot}")
            if not avx2_available:
                if scores.tobytes() != scalar_scores.reshape(-1).tobytes():
                    raise AssertionError(
                        f"scalar ggml F32-product/double-sum score mismatch at slot {slot}"
                    )
                if mixed.tobytes() != scalar_mix.reshape(-1).tobytes():
                    raise AssertionError(
                        f"scalar ggml F32-product/double-sum weighted mix mismatch at slot {slot}"
                    )
            elif (
                probabilities.tobytes() != expected_probabilities.tobytes()
                or mixed.tobytes() != expected_mix.tobytes()
            ):
                raise AssertionError(
                    f"AVX2/FMA scores or weighted mix differ bytewise at slot {slot}"
                )
            scalar_scores_out = np.empty_like(scores)
            scalar_probabilities = np.empty_like(probabilities)
            scalar_mixed = np.empty_like(mixed)
            if scalar_function(
                ptr(stack),
                ptr(query),
                TOKENS,
                STATES,
                EMBEDDING,
                ptr(scalar_scores_out),
                ptr(scalar_probabilities),
                ptr(scalar_mixed),
            ):
                raise AssertionError(f"forced scalar state-mix path rejected slot {slot}")
            scalar_mix_reference = np.empty((TOKENS, EMBEDDING), dtype=np.float32)
            for token in range(TOKENS):
                for lane in range(EMBEDDING):
                    dot = sum(
                        float(
                            np.float32(
                                scalar_probabilities[token * STATES + state]
                                * stack_f32[token, state, lane]
                            )
                        )
                        for state in range(STATES)
                    )
                    scalar_mix_reference[token, lane] = np.float32(dot)
            if (
                scalar_scores_out.tobytes() != scalar_scores.reshape(-1).tobytes()
                or scalar_mixed.tobytes() != scalar_mix_reference.reshape(-1).tobytes()
            ):
                raise AssertionError(f"forced scalar state-mix arithmetic differs at slot {slot}")
            if (
                float(np.max(np.abs(probabilities.reshape(TOKENS, STATES).sum(axis=1) - 1.0)))
                > 2e-6
            ):
                raise AssertionError(f"probability normalization mismatch at slot {slot}")
            controlled = np.empty(TOKENS * EMBEDDING, dtype=np.float32)
            status = control(
                ptr(mixed),
                ptr(visit["forget_gate"]["values"]),
                ptr(visit["gain_gate"]["values"]),
                ptr(visit["message"]["values"]),
                mixed.size,
                ptr(controlled),
            )
            if status != 0:
                raise AssertionError(f"C controller rejected computed mix at slot {slot}")
            control_error = float(
                np.max(
                    np.abs(
                        controlled.astype(np.float64)
                        - visit["control_output"]["values"].astype(np.float64)
                    )
                )
            )
            if control_error > 2e-4:
                raise AssertionError(
                    f"computed mix controller output differs at slot {slot}: {control_error}"
                )
            controller_max_error = max(controller_max_error, control_error)
            visit_results.append(
                {
                    "state_slot": int(slot),
                    "probabilities": int(probabilities.size),
                    "mix_outputs": int(mixed.size),
                    "probability_max_error_f64": probability_error,
                    "probability_capture_max_error": capture_probability_error,
                    "scaled_score_max_error_f64": float(
                        np.max(np.abs(scores.astype(np.float64) - scaled_scores.reshape(-1)))
                    ),
                    "mix_max_error_f64": mix_error,
                    "mix_capture_max_error": capture_mix_error,
                    "controller_output_max_error": control_error,
                }
            )
            probabilities_checked += int(probabilities.size)
            mix_checked += int(mixed.size)

        sentinel_scores = np.full(6, np.float32(19.0), dtype=np.float32)
        sentinel_probs = sentinel_scores.copy()
        sentinel_mix = np.full(8, np.float32(19.0), dtype=np.float32)
        small_stack = np.ones(8, dtype=np.float32)
        small_query = np.ones(2, dtype=np.float32)
        if (
            function(
                ptr(small_stack),
                ptr(small_query),
                1,
                0,
                2,
                ptr(sentinel_scores),
                ptr(sentinel_probs),
                ptr(sentinel_mix),
            )
            != 1
        ):
            raise AssertionError("zero state count was accepted")
        if (
            function(
                ptr(small_stack),
                ptr(small_query),
                1,
                2,
                2,
                ptr(sentinel_scores),
                ptr(sentinel_scores),
                ptr(sentinel_mix),
            )
            != 1
        ):
            raise AssertionError("overlapping output buffers were accepted")
        nonfinite = np.array([1.0, np.nan, 1.0, 1.0], dtype=np.float32)
        if (
            function(
                ptr(nonfinite),
                ptr(small_query),
                1,
                2,
                2,
                ptr(sentinel_scores),
                ptr(sentinel_probs),
                ptr(sentinel_mix),
            )
            != 3
        ):
            raise AssertionError("non-finite stack input was accepted")
        overflow_stack = np.array([np.finfo(np.float32).max, 0.0], dtype=np.float32)
        overflow_query = np.array([np.finfo(np.float32).max], dtype=np.float32)
        if (
            function(
                ptr(overflow_stack),
                ptr(overflow_query),
                1,
                2,
                1,
                ptr(sentinel_scores),
                ptr(sentinel_probs),
                ptr(sentinel_mix),
            )
            != 3
        ):
            raise AssertionError("scaled score overflow was accepted")
        if (
            not np.all(sentinel_scores == np.float32(19.0))
            or not np.all(sentinel_probs == np.float32(19.0))
            or not np.all(sentinel_mix == np.float32(19.0))
        ):
            raise AssertionError("failed state-mix call partially wrote outputs")

        result = {
            "task": "P1.278",
            "model_sha256": "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
            "source_revision": SOURCE_REVISION,
            "trace_sha256": TRACE_SHA256,
            "visits": visit_results,
            "probability_elements": probabilities_checked,
            "mix_elements": mix_checked,
            "controller_output_max_error": controller_max_error,
            "failure_atomicity": True,
            "no_avx": True,
            "full_runtime_claim": False,
            "pinned_scalar_product_order": "F32 multiply then double accumulate",
            "avx2_fma_runtime_dispatch_available": avx2_available,
            "forced_scalar_fallback_validated": True,
            "gpu_claim": False,
        }
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(
            f"PASS C state mix→controller: {probabilities_checked} probabilities, {mix_checked} mix outputs, max controller error {controller_max_error:.6g}; failure atomicity/no-AVX pass"
        )


if __name__ == "__main__":
    run()
