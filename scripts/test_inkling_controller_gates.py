#!/usr/bin/env python3
"""Validate catalog-backed controller projections and gates at captured visits."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import (
    load_catalog_payloads,
)
from verify_inkling_control_projection_capture import (
    parse as parse_projection,
)
from verify_inkling_ffn_multivisit_mix import parse as parse_control


def pointer(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def compile_operator(root: Path, output: Path):
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DINKLING_FORCE_SCALAR",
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
            "-lm",
            "-o",
            str(output),
        ],
        check=True,
    )


def from_hex(record: dict, count: int) -> np.ndarray:
    return np.fromiter(
        (float.fromhex(value) for value in str(record["values_hex"]).split(",")),
        dtype=np.float32,
        count=count,
    )


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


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
    with tempfile.TemporaryDirectory(prefix="inkling-controller-gates-") as directory:
        library_path = Path(directory) / "libinkling_f32_matvec.so"
        compile_operator(root, library_path)
        library = ctypes.CDLL(str(library_path))
        matvec = library.inkling_f32_matvec_apply
        float_pointer = ctypes.POINTER(ctypes.c_float)
        matvec.argtypes = [
            float_pointer,
            float_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            float_pointer,
        ]
        matvec.restype = ctypes.c_int
        libc = ctypes.CDLL("libm.so.6")
        tanhf = libc.tanhf
        tanhf.argtypes = [ctypes.c_float]
        tanhf.restype = ctypes.c_float

        for slot in ("29", "41"):
            down_input = from_hex(
                projection_visits[slot]["normalized_controller_input"],
                4608 * 8,
            ).reshape(8, 4608)
            down = np.empty((8, 64), dtype=np.float32)
            gain_values = np.empty((8, 2304), dtype=np.float32)
            forget_values = np.empty_like(gain_values)
            for token in range(8):
                code = matvec(
                    pointer(down_weights),
                    pointer(down_input[token]),
                    64,
                    4608,
                    pointer(down[token]),
                )
                if code:
                    raise AssertionError(f"ctrl_down failed at slot {slot}: {code}")
                code = matvec(
                    pointer(gain), pointer(down[token]), 2304, 64, pointer(gain_values[token])
                )
                if code:
                    raise AssertionError(f"ctrl_gain failed at slot {slot}: {code}")
                code = matvec(
                    pointer(forget), pointer(down[token]), 2304, 64, pointer(forget_values[token])
                )
                if code:
                    raise AssertionError(f"ctrl_forget failed at slot {slot}: {code}")

            gain_gate = np.fromiter(
                (tanhf(float(value)) for value in gain_values.flat),
                dtype=np.float32,
                count=gain_values.size,
            ).reshape(8, 2304)
            forget_gate = np.fromiter(
                (tanhf(float(value)) for value in forget_values.flat),
                dtype=np.float32,
                count=forget_values.size,
            ).reshape(8, 2304)
            captured_gain = control_visits[slot]["gain_gate"]["values"].reshape(8, 2304)
            captured_forget = control_visits[slot]["forget_gate"]["values"].reshape(8, 2304)
            gain_error = float(np.max(np.abs(gain_gate - captured_gain)))
            forget_error = float(np.max(np.abs(forget_gate - captured_forget)))
            if max(gain_error, forget_error) > 6e-6:
                raise AssertionError(
                    f"controller gate error exceeds 6e-6 at slot {slot}: "
                    f"gain={gain_error:.9g}, forget={forget_error:.9g}"
                )
            results[slot] = {
                "gain_gate_max_abs_error": gain_error,
                "forget_gate_max_abs_error": forget_error,
                "gain_gate_bitwise": gain_gate.tobytes() == captured_gain.tobytes(),
                "forget_gate_bitwise": forget_gate.tobytes() == captured_forget.tobytes(),
                "finite": bool(np.isfinite(gain_gate).all() and np.isfinite(forget_gate).all()),
                "down_weight": down_descriptor,
            }

    result = {
        "task": "P1.283",
        "model_sha256": digest(args.model),
        "projection_sidecar_sha256": digest(args.projection_sidecar),
        "catalog_bound_gain_weight": gain_descriptor,
        "catalog_bound_forget_weight": forget_descriptor,
        "gate_absolute_error_limit": 6e-6,
        "visits": results,
        "full_runtime_claim": False,
        "gpu_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                slot: {
                    "gain_max_abs": value["gain_gate_max_abs_error"],
                    "forget_max_abs": value["forget_gate_max_abs_error"],
                }
                for slot, value in results.items()
            }
        )
    )


if __name__ == "__main__":
    main()
