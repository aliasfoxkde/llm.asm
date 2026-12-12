#!/usr/bin/env python3
"""Reconstruct the captured three-state FFN mix stack from raw inputs."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import parse as parse_sidecar
from verify_inkling_ffn_multivisit_mix import MODEL_SHA256, REVISION
from verify_inkling_ffn_multivisit_mix import parse as parse_control

RAW_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"
TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"
SLOTS = ("29", "41")
ROWS = 8
STATES = 3
WIDTH = 2304
EPSILON = 1e-6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ptr(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--raw-sidecar", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.model) != MODEL_SHA256:
        raise ValueError("P1.293 model hash mismatch")
    if sha256(args.raw_sidecar) != RAW_SHA256:
        raise ValueError("P1.293 raw main FFN sidecar hash mismatch")
    if sha256(args.control_trace) != TRACE_SHA256:
        raise ValueError("P1.263 main FFN control trace hash mismatch")

    raw_meta, raw_visits = parse_sidecar(args.raw_sidecar)
    control_meta, control_visits = parse_control(
        args.control_trace, "inkling-ffn-control-capture-v2"
    )
    if (
        raw_meta.get("format") != "inkling-ffn-main-mix-raw-v1"
        or raw_meta.get("source_revision") != REVISION
        or raw_meta.get("prompt_token_count") != str(ROWS)
        or raw_meta.get("state_slots") != ",".join(SLOTS)
        or control_meta.get("source_revision") != REVISION
        or set(raw_visits) != set(SLOTS)
        or set(control_visits) != set(SLOTS)
    ):
        raise ValueError("raw/control trace identity differs")

    root = Path(__file__).resolve().parents[1]
    results = {}
    with tempfile.TemporaryDirectory(prefix="inkling-main-ffn-mix-raw-") as directory:
        library_path = Path(directory) / "libinkling_norm.so"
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
                str(root / "shared/inkling_norm.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        function = library.inkling_rms_norm_apply
        fptr = ctypes.POINTER(ctypes.c_float)
        function.argtypes = [fptr, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, fptr]
        function.restype = ctypes.c_int
        roles = (
            "block_last_raw_state",
            "block_previous_raw_state",
            "current_raw_state",
        )
        for slot in SLOTS:
            arrays = []
            for role in roles:
                record = raw_visits[slot][role]
                if (
                    record.get("type") != "f32"
                    or record.get("shape") != "2304,8,1,1"
                    or record.get("query_tensor") != "blk.11.ffn_res_query.weight"
                    or record.get("query_index") != "0"
                ):
                    raise ValueError(f"raw FFN state metadata differs at slot {slot}: {role}")
                arrays.append(
                    np.fromiter(
                        (float.fromhex(value) for value in str(record["values_hex"]).split(",")),
                        dtype=np.float32,
                        count=ROWS * WIDTH,
                    ).reshape(ROWS, WIDTH)
                )
            raw_stack = np.stack(arrays, axis=1).copy()
            normalized = np.empty_like(raw_stack)
            if function(
                ptr(raw_stack.reshape(ROWS * STATES, WIDTH)),
                ROWS * STATES,
                WIDTH,
                EPSILON,
                ptr(normalized.reshape(ROWS * STATES, WIDTH)),
            ):
                raise ValueError(f"C RMS rejected raw main FFN states at slot {slot}")
            expected_record = control_visits[slot]["normalized_state_stack"]
            if expected_record["meta"].get("shape") != "2304,3,8,1":
                raise ValueError(f"captured normalized FFN stack shape differs at slot {slot}")
            expected = expected_record["values"].reshape(ROWS, STATES, WIDTH)
            if normalized.tobytes() != expected.tobytes():
                raise AssertionError(f"C RMS reconstruction differs at slot {slot}")
            results[slot] = {
                "raw_state_elements": int(raw_stack.size),
                "normalized_state_elements": int(expected.size),
                "rms_epsilon": EPSILON,
                "bitwise": True,
                "all_finite": bool(np.isfinite(raw_stack).all()),
            }

    result = {
        "task": "P1.293",
        "model_sha256": MODEL_SHA256,
        "raw_sidecar_sha256": RAW_SHA256,
        "control_trace_sha256": TRACE_SHA256,
        "state_count": STATES,
        "embedding_width": WIDTH,
        "visits": results,
        "full_runtime_claim": False,
        "gpu_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
