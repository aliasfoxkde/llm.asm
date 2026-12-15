#!/usr/bin/env python3
"""Test the checked scalar F32 matvec against synthetic and captured data."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import (
    load_down_payload,
    parse,
)


def pointer(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def check_synthetic(operator) -> None:
    matrix = np.array([[1, 2, 3], [-2, 4, 0.5]], dtype=np.float32)
    vector = np.array([2, -1, 4], dtype=np.float32)
    output = np.full(2, -77, dtype=np.float32)
    assert operator(pointer(matrix), pointer(vector), 2, 3, pointer(output)) == 0
    assert np.array_equal(output, np.array([12, -6], dtype=np.float32))

    aliased = vector.copy()
    alias_matrix = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    assert operator(pointer(alias_matrix), pointer(aliased), 3, 3, pointer(aliased)) == 0
    assert np.array_equal(aliased, vector)

    bad_vector = np.array([1, math.nan, 3], dtype=np.float32)
    untouched = np.array([91, 92], dtype=np.float32)
    assert operator(pointer(matrix), pointer(bad_vector), 2, 3, pointer(untouched)) == 3
    assert np.array_equal(untouched, np.array([91, 92], dtype=np.float32))
    assert operator(None, pointer(vector), 2, 3, pointer(output)) == 1
    assert operator(pointer(matrix), pointer(vector), 0, 3, pointer(output)) == 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    metadata, visits = parse(args.sidecar)
    if metadata.get("state_slots") != "29,41":
        raise ValueError("controller capture slots differ")
    weights, descriptor = load_down_payload(args.model)

    with tempfile.TemporaryDirectory(prefix="inkling-f32-matvec-") as directory:
        library_path = Path(directory) / "libinkling_f32_matvec.so"
        compile_operator(root, library_path)
        library = ctypes.CDLL(str(library_path))
        operator = library.inkling_f32_matvec_apply
        float_pointer = ctypes.POINTER(ctypes.c_float)
        operator.argtypes = [
            float_pointer,
            float_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            float_pointer,
        ]
        operator.restype = ctypes.c_int
        check_synthetic(operator)

        maximum_errors = {}
        for slot in ("29", "41"):
            vector = np.fromiter(
                (
                    float.fromhex(value)
                    for value in str(
                        visits[slot]["normalized_controller_input"]["values_hex"]
                    ).split(",")
                ),
                dtype=np.float32,
                count=4608 * 8,
            ).reshape(8, 4608)
            captured = np.fromiter(
                (
                    float.fromhex(value)
                    for value in str(visits[slot]["controller_down_output"]["values_hex"]).split(
                        ","
                    )
                ),
                dtype=np.float32,
                count=64 * 8,
            ).reshape(8, 64)
            actual = np.empty_like(captured)
            for token in range(8):
                result = operator(
                    pointer(weights), pointer(vector[token]), 64, 4608, pointer(actual[token])
                )
                if result != 0:
                    raise AssertionError(f"operator failed at slot {slot}: {result}")
            error = np.abs(actual - captured)
            maximum_errors[slot] = float(error.max())
            if maximum_errors[slot] > 5e-6:
                raise AssertionError(
                    f"slot {slot} exceeds 5e-6 reference bound: {maximum_errors[slot]:.9g}"
                )

    result = {
        "task": "P1.282",
        "operator": "baseline-safe scalar F32 row-major matvec",
        "model_sha256": sha256(args.model),
        "sidecar_sha256": sha256(args.sidecar),
        "catalog_bound_weight": descriptor,
        "synthetic_exact": True,
        "failure_atomicity": True,
        "output_vector_alias_supported": True,
        "capture_max_absolute_error": maximum_errors,
        "capture_absolute_error_limit": 5e-6,
        "full_runtime_claim": False,
        "gpu_claim": False,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS checked scalar F32 matvec synthetic/failure/alias checks; "
        f"capture max abs errors: {maximum_errors}"
    )


if __name__ == "__main__":
    main()
