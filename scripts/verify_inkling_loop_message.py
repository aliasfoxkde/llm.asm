#!/usr/bin/env python3
"""Bind and evaluate the captured FFN loop-message state mix."""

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
    load_catalog_payload,
)
from verify_inkling_control_projection_capture import (
    parse as parse_sidecar,
)
from verify_inkling_ffn_multivisit_mix import (
    MODEL_SHA256,
    REVISION,
)
from verify_inkling_ffn_multivisit_mix import (
    parse as parse_control,
)

SIDE_CAR_SHA256 = "ab9e24d9d2f0da08beb755e06b1629f483a2dabd842c9af1c5265c3cde7c93bf"
SLOTS = ("29", "41")
STATE_WIDTH = 2304
STATE_COUNT = 2
TOKEN_COUNT = 8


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
    parser.add_argument("--message-sidecar", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if sha256(args.message_sidecar) != SIDE_CAR_SHA256:
        raise ValueError("P1.287 message sidecar hash mismatch")
    metadata, message_visits = parse_sidecar(args.message_sidecar)
    control_meta, control_visits = parse_control(
        args.control_trace, "inkling-ffn-control-capture-v2"
    )
    if (
        metadata.get("format") != "inkling-ffn-loop-message-v1"
        or metadata.get("source_revision") != REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("state_slots") != ",".join(SLOTS)
        or set(message_visits) != set(SLOTS)
        or control_meta.get("source_revision") != REVISION
        or set(control_visits) != set(SLOTS)
    ):
        raise ValueError("loop-message capture metadata differs")

    query_matrix, query_descriptor = load_catalog_payload(
        args.model, "blk.11.loop_msg_query.weight", (2304, 4)
    )
    query_index = 3
    query = query_matrix[query_index].copy()
    if query_descriptor["payload_sha256"] == "":
        raise AssertionError("catalog query payload hash is empty")

    root = Path(__file__).resolve().parents[1]
    results = {}
    with tempfile.TemporaryDirectory(prefix="inkling-loop-message-") as directory:
        library_path = Path(directory) / "libinkling_state_mix.so"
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
                str(root / "shared/inkling_state_mix.c"),
                str(root / "shared/inkling_state_mix_avx2.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        function = library.inkling_state_mix_apply
        pairwise_function = library.inkling_state_mix_apply_pairwise
        float_pointer = ctypes.POINTER(ctypes.c_float)
        function.argtypes = [
            float_pointer,
            float_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            float_pointer,
            float_pointer,
            float_pointer,
        ]
        function.restype = ctypes.c_int
        pairwise_function.argtypes = function.argtypes
        pairwise_function.restype = ctypes.c_int
        invalid_stack = np.zeros(TOKEN_COUNT * 3 * STATE_WIDTH, dtype=np.float32)
        invalid_scores = np.full(TOKEN_COUNT * 3, np.float32(17.0), dtype=np.float32)
        invalid_probabilities = invalid_scores.copy()
        invalid_output = np.full(TOKEN_COUNT * STATE_WIDTH, np.float32(17.0), dtype=np.float32)
        invalid_status = pairwise_function(
            ptr(invalid_stack),
            ptr(query),
            TOKEN_COUNT,
            3,
            STATE_WIDTH,
            ptr(invalid_scores),
            ptr(invalid_probabilities),
            ptr(invalid_output),
        )
        if (
            invalid_status != 1
            or not np.all(invalid_scores == 17.0)
            or not np.all(invalid_probabilities == 17.0)
            or not np.all(invalid_output == 17.0)
        ):
            raise AssertionError("pairwise API invalid-state failure is not atomic")

        for slot in SLOTS:
            record = message_visits[slot]["normalized_message_state_stack"]
            shape = tuple(map(int, str(record.get("shape", "")).split(",")))
            if (
                record.get("op") != "CONCAT"
                or record.get("type") != "f32"
                or shape != (STATE_WIDTH, STATE_COUNT, TOKEN_COUNT, 1)
                or record.get("query_tensor") != "blk.11.loop_msg_query.weight"
                or int(str(record.get("query_index", "-1"))) != query_index
            ):
                raise ValueError(f"message state stack/query ancestry differs at slot {slot}")
            stack = np.fromiter(
                (float.fromhex(value) for value in str(record["values_hex"]).split(",")),
                dtype=np.float32,
                count=STATE_WIDTH * STATE_COUNT * TOKEN_COUNT,
            ).reshape(TOKEN_COUNT, STATE_COUNT, STATE_WIDTH)
            scores = np.empty(TOKEN_COUNT * STATE_COUNT, dtype=np.float32)
            probabilities = np.empty_like(scores)
            mixed = np.empty((TOKEN_COUNT, STATE_WIDTH), dtype=np.float32)
            pairwise_mixed = np.empty_like(mixed)
            if function(
                ptr(stack),
                ptr(query),
                TOKEN_COUNT,
                STATE_COUNT,
                STATE_WIDTH,
                ptr(scores),
                ptr(probabilities),
                ptr(mixed),
            ):
                raise ValueError(f"C state mix rejected loop message at slot {slot}")
            if pairwise_function(
                ptr(stack),
                ptr(query),
                TOKEN_COUNT,
                STATE_COUNT,
                STATE_WIDTH,
                ptr(scores.copy()),
                ptr(probabilities.copy()),
                ptr(pairwise_mixed),
            ):
                raise ValueError(f"C pairwise state mix rejected loop message at slot {slot}")
            captured_scores = np.fromiter(
                (
                    float.fromhex(value)
                    for value in message_visits[slot]["message_score_output"]["values_hex"].split(
                        ","
                    )
                ),
                dtype=np.float32,
                count=TOKEN_COUNT * 4 * STATE_COUNT,
            ).reshape(TOKEN_COUNT, 4, STATE_COUNT)[:, query_index, :]
            captured_probabilities = np.fromiter(
                (
                    float.fromhex(value)
                    for value in message_visits[slot]["message_probabilities"]["values_hex"].split(
                        ","
                    )
                ),
                dtype=np.float32,
                count=TOKEN_COUNT * 4 * STATE_COUNT,
            ).reshape(TOKEN_COUNT, 4, STATE_COUNT)[:, query_index, :]
            captured_output = np.fromiter(
                (
                    float.fromhex(value)
                    for value in message_visits[slot]["message_mix_output"]["values_hex"].split(",")
                ),
                dtype=np.float32,
                count=4 * STATE_WIDTH * TOKEN_COUNT,
            ).reshape(TOKEN_COUNT, STATE_WIDTH, 4)[:, :, query_index]
            scaled_captured_scores = captured_scores * np.float32(1.0 / np.sqrt(STATE_WIDTH))
            captured_message = control_visits[slot]["message"]["values"].reshape(
                TOKEN_COUNT, STATE_WIDTH
            )
            delta = np.abs(mixed - captured_output)
            pairwise_delta = np.abs(pairwise_mixed - captured_output)
            if (
                scaled_captured_scores.tobytes()
                != scores.reshape(TOKEN_COUNT, STATE_COUNT).tobytes()
                or captured_probabilities.tobytes()
                != probabilities.reshape(TOKEN_COUNT, STATE_COUNT).tobytes()
                or captured_output.tobytes() != captured_message.tobytes()
                or pairwise_mixed.tobytes() != captured_output.tobytes()
            ):
                raise AssertionError(f"loop-message math is not bytewise exact at slot {slot}")
            results[slot] = {
                "state_stack_elements": int(stack.size),
                "message_elements": int(captured_message.size),
                "scores_bitwise": scaled_captured_scores.tobytes()
                == scores.reshape(TOKEN_COUNT, STATE_COUNT).tobytes(),
                "probabilities_bitwise": captured_probabilities.tobytes()
                == probabilities.reshape(TOKEN_COUNT, STATE_COUNT).tobytes(),
                "message_bitwise": captured_output.tobytes() == captured_message.tobytes(),
                "pairwise_c_message_bitwise": pairwise_mixed.tobytes() == captured_output.tobytes(),
                "existing_c_message_bitwise": mixed.tobytes() == captured_output.tobytes(),
                "message_max_abs_error": float(delta.max()),
                "message_rms_error": float(np.sqrt(np.mean(delta * delta))),
                "pairwise_message_max_abs_error": float(pairwise_delta.max()),
                "all_finite": bool(np.isfinite(mixed).all()),
            }

    result = {
        "task": "P1.287",
        "model_sha256": MODEL_SHA256,
        "message_sidecar_sha256": SIDE_CAR_SHA256,
        "catalog_bound_query": query_descriptor,
        "query_index": query_index,
        "state_count": STATE_COUNT,
        "pairwise_invalid_state_failure_atomic": True,
        "visits": results,
        "primary_control_trace_sha256": sha256(args.control_trace),
        "full_runtime_claim": False,
        "gpu_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
