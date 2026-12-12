#!/usr/bin/env python3
"""Reconstruct the P1.287 normalized loop-message stack from raw states."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import parse
from verify_inkling_ffn_multivisit_mix import MODEL_SHA256, REVISION

RAW_SHA256 = "fcd86cbcfd3cff2f14015c81ba0005b9afb6d7e76c779690311231f943559703"
NORMALIZED_SHA256 = "ab9e24d9d2f0da08beb755e06b1629f483a2dabd842c9af1c5265c3cde7c93bf"
SLOTS = ("29", "41")
ROWS = 8
STATES = 2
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
    parser.add_argument("--normalized-sidecar", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.model) != MODEL_SHA256:
        raise ValueError("P1.290 model hash mismatch")
    if RAW_SHA256 and sha256(args.raw_sidecar) != RAW_SHA256:
        raise ValueError("P1.290 raw-state sidecar hash mismatch")
    if sha256(args.normalized_sidecar) != NORMALIZED_SHA256:
        raise ValueError("P1.287 normalized-state sidecar hash mismatch")

    raw_meta, raw_visits = parse(args.raw_sidecar)
    normalized_meta, normalized_visits = parse(args.normalized_sidecar)
    for metadata, expected_format in (
        (raw_meta, "inkling-ffn-loop-message-raw-v1"),
        (normalized_meta, "inkling-ffn-loop-message-v1"),
    ):
        if (
            metadata.get("format") != expected_format
            or metadata.get("source_revision") != REVISION
            or metadata.get("prompt_token_count") != str(ROWS)
            or metadata.get("state_slots") != ",".join(SLOTS)
        ):
            raise ValueError("P1.290/P1.287 sidecar identity differs")
    if set(raw_visits) != set(SLOTS) or set(normalized_visits) != set(SLOTS):
        raise ValueError("raw or normalized sidecar visit set differs")

    root = Path(__file__).resolve().parents[1]
    results = {}
    with tempfile.TemporaryDirectory(prefix="inkling-loop-message-raw-") as directory:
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
        function.argtypes = [
            fptr,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            fptr,
        ]
        function.restype = ctypes.c_int
        for slot in SLOTS:
            raw_visit = raw_visits[slot]
            state_arrays = []
            for role in ("bank_block_raw_state", "bank_out_raw_state"):
                record = raw_visit[role]
                if (
                    record.get("op") != "ADD"
                    or record.get("type") != "f32"
                    or record.get("shape") != "2304,8,1,1"
                    or record.get("query_tensor") != "blk.11.loop_msg_query.weight"
                    or record.get("query_index") != "3"
                ):
                    raise ValueError(f"raw message source metadata differs at slot {slot}: {role}")
                state_arrays.append(
                    np.fromiter(
                        (float.fromhex(value) for value in str(record["values_hex"]).split(",")),
                        dtype=np.float32,
                        count=ROWS * WIDTH,
                    ).reshape(ROWS, WIDTH)
                )
            raw_stack = np.stack(state_arrays, axis=1).copy()
            reconstructed = np.empty((ROWS, STATES, WIDTH), dtype=np.float32)
            if function(
                ptr(raw_stack.reshape(ROWS * STATES, WIDTH)),
                ROWS * STATES,
                WIDTH,
                EPSILON,
                ptr(reconstructed),
            ):
                raise ValueError(f"C RMS rejected raw loop-message states at slot {slot}")
            normalized_record = normalized_visits[slot]["normalized_message_state_stack"]
            if (
                normalized_record.get("op") != "CONCAT"
                or normalized_record.get("shape") != "2304,2,8,1"
            ):
                raise ValueError(f"normalized message stack metadata differs at slot {slot}")
            captured = np.fromiter(
                (float.fromhex(value) for value in str(normalized_record["values_hex"]).split(",")),
                dtype=np.float32,
                count=ROWS * STATES * WIDTH,
            ).reshape(ROWS, STATES, WIDTH)
            if reconstructed.tobytes() != captured.tobytes():
                raise AssertionError(f"C RMS reconstruction differs at slot {slot}")
            results[slot] = {
                "raw_state_elements": int(raw_stack.size),
                "normalized_state_elements": int(captured.size),
                "rms_epsilon": EPSILON,
                "bitwise": True,
                "all_finite": bool(np.isfinite(raw_stack).all()),
            }

    result = {
        "task": "P1.290",
        "model_sha256": MODEL_SHA256,
        "raw_sidecar_sha256": sha256(args.raw_sidecar),
        "normalized_sidecar_sha256": NORMALIZED_SHA256,
        "rows": ROWS,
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
