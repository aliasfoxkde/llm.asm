#!/usr/bin/env python3
"""Validate computed gates through the checked C controller operator."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from test_inkling_controller_gates import digest, from_hex
from verify_inkling_control_projection_capture import (
    load_catalog_payloads,
)
from verify_inkling_control_projection_capture import (
    parse as parse_projection,
)
from verify_inkling_ffn_multivisit_mix import parse as parse_control


def pointer(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def compile_operators(root: Path, output: Path):
    subprocess.run(
        [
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
            str(root / "shared/inkling_f32_matvec.c"),
            str(root / "shared/inkling_f32_matvec_avx2.c"),
            str(root / "shared/inkling_control.c"),
            "-lm",
            "-o",
            str(output),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--projection-sidecar", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    _, projection_visits = parse_projection(args.projection_sidecar)
    _, control_visits = parse_control(args.control_trace, "inkling-ffn-control-capture-v2")
    weights = load_catalog_payloads(
        args.model,
        {
            "blk.11.loop_ffn_ctrl_gain.weight": (64, 2304),
            "blk.11.loop_ffn_ctrl_forget.weight": (64, 2304),
            "blk.11.loop_ffn_ctrl_down.weight": (4608, 64),
        },
    )
    gain, gain_descriptor = weights["blk.11.loop_ffn_ctrl_gain.weight"]
    forget, forget_descriptor = weights["blk.11.loop_ffn_ctrl_forget.weight"]
    down_weights, down_descriptor = weights["blk.11.loop_ffn_ctrl_down.weight"]

    results = {}
    with tempfile.TemporaryDirectory(prefix="inkling-controller-output-") as directory:
        library_path = Path(directory) / "libinkling_controller.so"
        compile_operators(root, library_path)
        library = ctypes.CDLL(str(library_path))
        float_pointer = ctypes.POINTER(ctypes.c_float)
        matvec = library.inkling_f32_matvec_apply
        matvec.argtypes = [
            float_pointer,
            float_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            float_pointer,
        ]
        matvec.restype = ctypes.c_int
        avx2_available = library.inkling_f32_matvec_avx2_available
        avx2_available.restype = ctypes.c_int
        if not avx2_available():
            raise RuntimeError("capture parity test requires AVX2/FMA dispatch")
        controller = library.inkling_control_apply
        controller.argtypes = [
            float_pointer,
            float_pointer,
            float_pointer,
            float_pointer,
            ctypes.c_uint64,
            float_pointer,
        ]
        controller.restype = ctypes.c_int
        libc = ctypes.CDLL("libm.so.6")
        tanhf = libc.tanhf
        tanhf.argtypes = [ctypes.c_float]
        tanhf.restype = ctypes.c_float

        for slot in ("29", "41"):
            normalized = from_hex(
                projection_visits[slot]["normalized_controller_input"],
                4608 * 8,
            ).reshape(8, 4608)
            captured_down = from_hex(
                projection_visits[slot]["controller_down_output"], 64 * 8
            ).reshape(8, 64)
            down = np.empty((8, 64), dtype=np.float32)
            gain_projection = np.empty((8, 2304), dtype=np.float32)
            forget_projection = np.empty_like(gain_projection)
            for token in range(8):
                if matvec(
                    pointer(down_weights),
                    pointer(normalized[token]),
                    64,
                    4608,
                    pointer(down[token]),
                ):
                    raise AssertionError(f"ctrl_down failed at slot {slot}")
                if matvec(
                    pointer(gain), pointer(down[token]), 2304, 64, pointer(gain_projection[token])
                ):
                    raise AssertionError(f"ctrl_gain failed at slot {slot}")
                if matvec(
                    pointer(forget),
                    pointer(down[token]),
                    2304,
                    64,
                    pointer(forget_projection[token]),
                ):
                    raise AssertionError(f"ctrl_forget failed at slot {slot}")
            gain_gate = np.fromiter(
                (tanhf(float(value)) for value in gain_projection.flat),
                dtype=np.float32,
                count=gain_projection.size,
            ).reshape(8, 2304)
            forget_gate = np.fromiter(
                (tanhf(float(value)) for value in forget_projection.flat),
                dtype=np.float32,
                count=forget_projection.size,
            ).reshape(8, 2304)
            captured = control_visits[slot]
            captured_gain = captured["gain_gate"]["values"].reshape(8, 2304)
            captured_forget = captured["forget_gate"]["values"].reshape(8, 2304)
            gate_error = max(
                float(np.max(np.abs(gain_gate - captured_gain))),
                float(np.max(np.abs(forget_gate - captured_forget))),
            )
            if gate_error > 6e-6:
                raise AssertionError(f"computed gates exceed 6e-6 at slot {slot}")

            down_error = float(np.max(np.abs(down - captured_down)))
            captured_down_gain = np.empty_like(gain_projection)
            captured_down_forget = np.empty_like(forget_projection)
            for token in range(8):
                if matvec(
                    pointer(gain),
                    pointer(captured_down[token]),
                    2304,
                    64,
                    pointer(captured_down_gain[token]),
                ):
                    raise AssertionError(f"captured ctrl_gain failed at slot {slot}")
                if matvec(
                    pointer(forget),
                    pointer(captured_down[token]),
                    2304,
                    64,
                    pointer(captured_down_forget[token]),
                ):
                    raise AssertionError(f"captured ctrl_forget failed at slot {slot}")
            captured_down_gain_gate = np.fromiter(
                (tanhf(float(value)) for value in captured_down_gain.flat),
                dtype=np.float32,
                count=captured_down_gain.size,
            ).reshape(8, 2304)
            captured_down_forget_gate = np.fromiter(
                (tanhf(float(value)) for value in captured_down_forget.flat),
                dtype=np.float32,
                count=captured_down_forget.size,
            ).reshape(8, 2304)
            captured_down_gate_error = max(
                float(np.max(np.abs(captured_down_gain_gate - captured_gain))),
                float(np.max(np.abs(captured_down_forget_gate - captured_forget))),
            )

            current = captured["mixed_cur"]["values"].reshape(8, 2304)
            message = captured["message"]["values"].reshape(8, 2304)
            actual = np.empty_like(current)
            for token in range(8):
                code = controller(
                    pointer(current[token]),
                    pointer(forget_gate[token]),
                    pointer(gain_gate[token]),
                    pointer(message[token]),
                    2304,
                    pointer(actual[token]),
                )
                if code:
                    raise AssertionError(f"C controller failed at slot {slot}: {code}")
            expected = captured["control_output"]["values"].reshape(8, 2304)
            error = float(np.max(np.abs(actual - expected)))
            if actual.tobytes() != expected.tobytes():
                raise AssertionError(
                    f"computed controller output is not bytewise at slot {slot}: "
                    f"max abs error {error:.9g}"
                )
            captured_down_output = np.empty_like(current)
            for token in range(8):
                code = controller(
                    pointer(current[token]),
                    pointer(captured_down_forget_gate[token]),
                    pointer(captured_down_gain_gate[token]),
                    pointer(message[token]),
                    2304,
                    pointer(captured_down_output[token]),
                )
                if code:
                    raise AssertionError(
                        f"captured-down C controller failed at slot {slot}: {code}"
                    )
            captured_down_output_error = float(np.max(np.abs(captured_down_output - expected)))
            results[slot] = {
                "ctrl_down_max_abs_error": down_error,
                "computed_gate_max_abs_error": gate_error,
                "controller_output_max_abs_error": error,
                "controller_output_within_2e-5": error <= 2e-5,
                "controller_output_bitwise": actual.tobytes() == expected.tobytes(),
                "captured_down_gate_max_abs_error": captured_down_gate_error,
                "captured_down_controller_output_max_abs_error": captured_down_output_error,
                "output_finite": bool(np.isfinite(actual).all()),
            }

    result = {
        "task": "P1.284",
        "model_sha256": digest(args.model),
        "projection_sidecar_sha256": digest(args.projection_sidecar),
        "catalog_bound_down_weight": down_descriptor,
        "catalog_bound_gain_weight": gain_descriptor,
        "catalog_bound_forget_weight": forget_descriptor,
        "gate_absolute_error_limit": 6e-6,
        "controller_output_absolute_error_limit": 2e-5,
        "runtime_avx2_fma_dispatch": True,
        "visits": results,
        "full_runtime_claim": False,
        "gpu_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({slot: value for slot, value in results.items()}))


if __name__ == "__main__":
    main()
