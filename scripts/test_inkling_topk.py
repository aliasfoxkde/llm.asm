#!/usr/bin/env python3
"""Test the portable C top-k kernel and pinned Inkling route selections."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_topk_capture import MODEL_SHA256, SOURCE_REVISION, parse

TRACE_SHA256 = "550941e39181f1ce839f3a21b68580217b7531749c83d1a51406ed0c5298b2c0"
SLOTS = ("11", "29", "41")
EXPERTS = 128
TOKENS = 8
TOP_K = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_library(root: Path, output: Path) -> None:
    command = [
        os.environ.get("CC", "cc"),
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-ffp-contract=off",
        "-fno-tree-vectorize",
        "-fPIC",
        "-shared",
        "-march=x86-64",
        "-mno-avx",
        "-mno-avx2",
        "-mno-fma",
        "-I",
        str(root / "shared"),
        str(root / "shared/inkling_topk.c"),
        "-lm",
        "-o",
        str(output),
    ]
    subprocess.run(command, check=True)


def test_synthetic(function) -> None:
    scores = np.array([[2.0, 3.0, 3.0, -1.0], [0.0, 5.0, 4.0, 2.0]], dtype=np.float32)
    output = np.full((2, 2), -99, dtype=np.int32)
    result = function(
        scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        2,
        4,
        2,
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if result != 0 or output.tolist() != [[1, 2], [1, 2]]:
        raise AssertionError(
            f"synthetic stable top-k test failed: status={result}, output={output}"
        )

    invalid = scores.copy()
    invalid[0, 0] = np.nan
    untouched = np.full((2, 2), -7, dtype=np.int32)
    result = function(
        invalid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        2,
        4,
        2,
        untouched.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if result != 3 or not np.all(untouched == -7):
        raise AssertionError("non-finite failure must preserve output")


def validate(root: Path, trace: Path) -> dict:
    if sha256(trace) != TRACE_SHA256:
        raise ValueError("pinned P1.231 trace hash mismatch")
    metadata, visits = parse(trace)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
    ):
        raise ValueError("pinned source or route visits differ")

    with tempfile.TemporaryDirectory(prefix="p1-296-topk-") as temp:
        library_path = Path(temp) / "libinkling_topk.so"
        build_library(root, library_path)
        library = ctypes.CDLL(str(library_path))
        function = library.inkling_topk_f32
        float_pointer = ctypes.POINTER(ctypes.c_float)
        index_pointer = ctypes.POINTER(ctypes.c_int32)
        function.argtypes = [
            float_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            index_pointer,
        ]
        function.restype = ctypes.c_int
        test_synthetic(function)

        results = []
        for slot in SLOTS:
            scores = visits[slot]["roles"]["biased_scores"]["values"].reshape(TOKENS, EXPERTS)
            expected = visits[slot]["roles"]["selected_experts"]["values"].reshape(TOKENS, TOP_K)
            actual = np.empty((TOKENS, TOP_K), dtype=np.int32)
            status = function(
                scores.ctypes.data_as(float_pointer),
                TOKENS,
                EXPERTS,
                TOP_K,
                actual.ctypes.data_as(index_pointer),
            )
            if status != 0 or actual.tobytes() != expected.tobytes():
                raise AssertionError(f"CPU top-k differs at slot {slot}: status={status}")
            results.append(
                {
                    "state_slot": int(slot),
                    "rows": TOKENS,
                    "expert_count": EXPERTS,
                    "top_k": TOP_K,
                    "selected_ids_bitwise": True,
                }
            )

    return {
        "task": "P1.296",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference_trace_sha256": TRACE_SHA256,
        "implementation": "portable baseline C; insertion into descending top-k; lower expert ID wins exact score ties",
        "synthetic_tie_and_nonfinite_tests": True,
        "visits": results,
        "input_scores_source": "pinned upstream biased F32 callback capture",
        "router_score_generation_validated": False,
        "full_runtime_claim": False,
        "gpu_claim": False,
        "performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.root, args.trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS baseline C top-k matches the captured expert IDs at slots 11/29/41")


if __name__ == "__main__":
    main()
