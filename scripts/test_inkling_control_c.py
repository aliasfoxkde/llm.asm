#!/usr/bin/env python3
"""Exercise the baseline-safe C Inkling controller against model captures."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_ffn_multivisit_mix import parse

TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"


def float_pointer(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def build_library(directory: Path, no_avx: bool = False) -> Path:
    source = Path("shared/inkling_control.c")
    header = Path("shared/inkling_control.h")
    library = directory / "libinkling_control.so"
    flags = [
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-ffp-contract=off",
        "-fno-tree-vectorize",
        "-fPIC",
    ]
    if no_avx:
        flags += ["-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-fma", "-mno-f16c"]
    subprocess.run(["cc", *flags, "-shared", str(source), "-lm", "-o", str(library)], check=True)
    if not source.is_file() or not header.is_file():
        raise ValueError("C controller source/header missing")
    return library


def require_isa_object(directory: Path) -> None:
    obj = directory / "inkling_control.o"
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
            "-c",
            "shared/inkling_control.c",
            "-o",
            str(obj),
        ],
        check=True,
    )
    disassembly = subprocess.run(
        ["objdump", "-d", str(obj)], check=True, capture_output=True, text=True
    ).stdout
    vex = [line for line in disassembly.splitlines() if re.search(r"\t(v[a-z0-9]+)\s", line)]
    if vex:
        raise AssertionError(f"AVX/VEX instruction found: {vex[0]}")


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    if digest != TRACE_SHA256:
        raise ValueError("P1.263 trace hash mismatch")
    metadata, visits = parse(args.trace, "inkling-ffn-control-capture-v2")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("state_slots") != "29,41"
    ):
        raise ValueError("P1.263 capture source/prompt/visit metadata mismatch")
    if set(visits) != {"29", "41"}:
        raise ValueError("expected actual layer-11 captures at slots 29 and 41")

    with tempfile.TemporaryDirectory(prefix="inkling-control-") as temp:
        directory = Path(temp)
        library = ctypes.CDLL(str(build_library(directory, no_avx=True)))
        function = library.inkling_control_apply
        fptr = ctypes.POINTER(ctypes.c_float)
        function.argtypes = [fptr, fptr, fptr, fptr, ctypes.c_uint64, fptr]
        function.restype = ctypes.c_int
        require_isa_object(directory)

        checked = 0
        for slot in ("29", "41"):
            visit = visits[slot]
            inputs = [
                visit[name]["values"].copy()
                for name in ("mixed_cur", "forget_gate", "gain_gate", "message")
            ]
            expected = visit["control_output"]["values"]
            output = np.full(expected.size, np.float32(123.0), dtype=np.float32)
            status = function(
                *(float_pointer(item) for item in inputs), expected.size, float_pointer(output)
            )
            if status != 0 or output.tobytes() != expected.tobytes():
                raise AssertionError(f"captured control output differs at slot {slot}")

            forget_product = (inputs[1] * inputs[0]).astype(np.float32)
            difference = (inputs[0] - forget_product).astype(np.float32)
            gain_product = (inputs[2] * inputs[3]).astype(np.float32)
            reference = (difference + gain_product).astype(np.float32)
            if reference.tobytes() != expected.tobytes():
                raise AssertionError(f"independent ordered F32 reference differs at slot {slot}")
            checked += expected.size

        sentinel = np.full(2, np.float32(77.0), dtype=np.float32)
        one = np.array([1.0, 1.0], dtype=np.float32)
        zero = np.zeros(2, dtype=np.float32)
        if (
            function(
                float_pointer(one),
                float_pointer(zero),
                float_pointer(zero),
                float_pointer(one),
                0,
                float_pointer(sentinel),
            )
            != 1
        ):
            raise AssertionError("zero element count was not rejected")
        if sentinel.tobytes() != np.full(2, np.float32(77.0), dtype=np.float32).tobytes():
            raise AssertionError("invalid call partially wrote output")

        nonfinite = np.array([0.0, np.nan], dtype=np.float32)
        if (
            function(
                float_pointer(one),
                float_pointer(nonfinite),
                float_pointer(zero),
                float_pointer(one),
                2,
                float_pointer(sentinel),
            )
            != 3
        ):
            raise AssertionError("NaN input was not rejected")
        if sentinel.tobytes() != np.full(2, np.float32(77.0), dtype=np.float32).tobytes():
            raise AssertionError("non-finite input partially wrote output")

        huge = np.array([1.0, 1.0e30], dtype=np.float32)
        huge_gate = np.array([0.0, 1.0e30], dtype=np.float32)
        if (
            function(
                float_pointer(huge),
                float_pointer(huge_gate),
                float_pointer(zero),
                float_pointer(one),
                2,
                float_pointer(sentinel),
            )
            != 3
        ):
            raise AssertionError("overflow was not rejected")
        if sentinel.tobytes() != np.full(2, np.float32(77.0), dtype=np.float32).tobytes():
            raise AssertionError("overflow partially wrote output")

        alias_cur = np.array([2.0], dtype=np.float32)
        alias_forget = np.array([0.25], dtype=np.float32)
        alias_gain = np.array([0.5], dtype=np.float32)
        alias_message = np.array([4.0], dtype=np.float32)
        if (
            function(
                float_pointer(alias_cur),
                float_pointer(alias_forget),
                float_pointer(alias_gain),
                float_pointer(alias_message),
                1,
                float_pointer(alias_cur),
            )
            != 0
        ):
            raise AssertionError("in-place output alias was rejected")
        if alias_cur[0] != np.float32(3.5):
            raise AssertionError("in-place output alias produced the wrong value")

        print(
            f"PASS C controller: {checked} model outputs exact at slots 29/41; failure atomicity and no-AVX gates pass"
        )


if __name__ == "__main__":
    run()
