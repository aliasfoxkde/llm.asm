#!/usr/bin/env python3
"""Test baseline-safe C RMS and learned-weight operators on model captures."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_ffn_multivisit_mix import parse as parse_mix
from verify_inkling_ffn_norm_capture import parse as parse_rms
from verify_inkling_ffn_norm_weight_capture import parse as parse_weight

CONTROL_TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"
RMS_TRACE_SHA256 = "e5912b72b7e2a6abb15297d695c4d56b40f5ef5a053dd2b8deb18a815891c1ca"
WEIGHT_TRACE_SHA256 = "61ffd8c58dc276b0d037617042470892751977cb21759d9cde83b2901b06f359"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"


def ptr(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def compile(directory: Path) -> Path:
    library = directory / "libinkling_norm.so"
    common = [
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
    subprocess.run(
        [
            *common,
            "-fPIC",
            "-shared",
            "shared/inkling_control.c",
            "shared/inkling_norm.c",
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
    )
    obj = directory / "inkling_norm.o"
    subprocess.run([*common, "-c", "shared/inkling_norm.c", "-o", str(obj)], check=True)
    disassembly = subprocess.run(
        ["objdump", "-d", str(obj)], check=True, capture_output=True, text=True
    ).stdout
    if any(re.search(r"\t(v[a-z0-9]+)\s", line) for line in disassembly.splitlines()):
        raise AssertionError("AVX/VEX instruction found in baseline norm object")
    return library


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--rms-trace", type=Path, required=True)
    parser.add_argument("--weight-trace", type=Path, required=True)
    args = parser.parse_args()
    for path, expected in (
        (args.control_trace, CONTROL_TRACE_SHA256),
        (args.rms_trace, RMS_TRACE_SHA256),
        (args.weight_trace, WEIGHT_TRACE_SHA256),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"pinned trace hash mismatch: {path}")
    control_meta, control_visits = parse_mix(args.control_trace, "inkling-ffn-control-capture-v2")
    rms_meta, rms_visits = parse_rms(args.rms_trace, "inkling-ffn-norm-capture-v1")
    weight_meta, weight_visits = parse_weight(
        args.weight_trace, "inkling-ffn-norm-weight-capture-v1"
    )
    for metadata in (control_meta, rms_meta, weight_meta):
        if (
            metadata.get("source_revision") != SOURCE_REVISION
            or metadata.get("prompt_token_count") != "8"
        ):
            raise ValueError("capture source/prompt mismatch")
    if weight_meta.get("model_sha256") not in (None, MODEL_SHA256):
        raise ValueError("model metadata mismatch")
    if (
        set(control_visits) != {"29", "41"}
        or set(rms_visits) != {"11", "29", "41"}
        or set(weight_visits) != {"11", "29", "41"}
    ):
        raise ValueError("capture visit set differs")

    with tempfile.TemporaryDirectory(prefix="inkling-norm-") as temp:
        library = ctypes.CDLL(str(compile(Path(temp))))
        fptr = ctypes.POINTER(ctypes.c_float)
        control_fn = library.inkling_control_apply
        control_fn.argtypes = [fptr, fptr, fptr, fptr, ctypes.c_uint64, fptr]
        control_fn.restype = ctypes.c_int
        rms_fn = library.inkling_rms_norm_apply
        rms_fn.argtypes = [fptr, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, fptr]
        rms_fn.restype = ctypes.c_int
        weight_fn = library.inkling_norm_weight_apply
        weight_fn.argtypes = [fptr, fptr, ctypes.c_uint64, ctypes.c_uint64, fptr]
        weight_fn.restype = ctypes.c_int

        checked = 0
        for slot in ("29", "41"):
            control_inputs = [
                control_visits[slot][name]["values"].copy()
                for name in ("mixed_cur", "forget_gate", "gain_gate", "message")
            ]
            source = np.full(control_inputs[0].size, np.float32(91.0), dtype=np.float32)
            if control_fn(*(ptr(item) for item in control_inputs), source.size, ptr(source)) != 0:
                raise AssertionError(f"controller failed before RMS at slot {slot}")
            if source.tobytes() != rms_visits[slot]["roles"]["norm_input"]["values"].tobytes():
                raise AssertionError(
                    f"controller output does not feed captured RMS input at slot {slot}"
                )
            expected_norm = rms_visits[slot]["roles"]["norm_output"]["values"]
            weight = weight_visits[slot]["roles"]["norm_weight"]["values"].copy()
            expected_weighted = weight_visits[slot]["roles"]["weighted_output"]["values"]
            normalized = np.full_like(source, np.float32(91.0))
            if rms_fn(ptr(source), 8, 2304, np.float32(1e-6), ptr(normalized)) != 0:
                raise AssertionError(f"RMS operator failed at slot {slot}")
            if normalized.tobytes() != expected_norm.tobytes():
                raise AssertionError(f"RMS output differs from capture at slot {slot}")
            weighted = np.full_like(source, np.float32(91.0))
            if weight_fn(ptr(normalized), ptr(weight), normalized.size, 2304, ptr(weighted)) != 0:
                raise AssertionError(f"norm-weight operator failed at slot {slot}")
            if weighted.tobytes() != expected_weighted.tobytes():
                raise AssertionError(f"weighted output differs from capture at slot {slot}")
            checked += int(source.size)

        sentinel = np.full(4, np.float32(23.0), dtype=np.float32)
        finite = np.ones(4, dtype=np.float32)
        zeros = np.zeros(4, dtype=np.float32)
        if rms_fn(ptr(finite), 0, 4, np.float32(1e-6), ptr(sentinel)) != 1:
            raise AssertionError("zero row count was accepted")
        if rms_fn(ptr(finite), 1, 4, np.float32(float("nan")), ptr(sentinel)) != 1:
            raise AssertionError("NaN epsilon was accepted")
        nonfinite = np.array([1.0, np.nan, 1.0, 1.0], dtype=np.float32)
        if rms_fn(ptr(nonfinite), 1, 4, np.float32(1e-6), ptr(sentinel)) != 3:
            raise AssertionError("non-finite RMS input was accepted")
        if rms_fn(ptr(zeros), 1, 4, np.float32(0.0), ptr(sentinel)) != 3:
            raise AssertionError("zero epsilon produced an accepted infinite scale")
        huge = np.array([1.0e30, 0.0, 0.0, 0.0], dtype=np.float32)
        if rms_fn(ptr(huge), 1, 4, np.float32(1e-6), ptr(sentinel)) != 3:
            raise AssertionError("RMS square overflow was accepted")
        if not np.array_equal(sentinel, np.full(4, np.float32(23.0), dtype=np.float32)):
            raise AssertionError("failed RMS call partially wrote output")

        if weight_fn(ptr(finite), ptr(finite), 3, 2, ptr(sentinel)) != 1:
            raise AssertionError("non-divisible weight element count was accepted")
        huge_weight = np.array([1e30, 1.0], dtype=np.float32)
        huge_normalized = np.array([1e30, 1.0, 1.0, 1.0], dtype=np.float32)
        if weight_fn(ptr(huge_normalized), ptr(huge_weight), 4, 2, ptr(sentinel)) != 3:
            raise AssertionError("norm-weight overflow was accepted")
        if not np.array_equal(sentinel, np.full(4, np.float32(23.0), dtype=np.float32)):
            raise AssertionError("failed weight call partially wrote output")

        alias = np.array([3.0, 4.0], dtype=np.float32)
        if rms_fn(ptr(alias), 1, 2, np.float32(1e-6), ptr(alias)) != 0:
            raise AssertionError("in-place RMS output alias failed")
        alias_weight = np.array([2.0, 0.5], dtype=np.float32)
        if weight_fn(ptr(alias), ptr(alias_weight), 2, 2, ptr(alias)) != 0:
            raise AssertionError("in-place norm-weight output alias failed")
        print(
            f"PASS C RMS/norm-weight operators: {checked} model values exact at slots 29/41; atomicity and no-AVX pass"
        )


if __name__ == "__main__":
    run()
