#!/usr/bin/env python3
"""Verify per-state RMS normalization and concatenation for layer-11 FFN mix."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
EMBEDDING = 2304
TOKENS = 8
STATE_COUNT = 3
RMS_EPSILON = 1e-6
RMS_TOLERANCE = 5e-4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_roles(path: Path, format_name: str) -> tuple[dict[str, str], list[dict[str, dict]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: list[dict[str, dict]] = []
    current_visit: dict[str, dict] | None = None
    current_visit_label: str | None = None
    current_role: str | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != f"format\t{format_name}":
            raise ValueError(f"trace format mismatch for {path}")
        for line_number, line in enumerate(stream, 2):
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed line {line_number} in {path}")
            if key == "visit":
                if value != current_visit_label:
                    current_visit = {}
                    visits.append(current_visit)
                    current_visit_label = value
                current_role = None
            elif key == "role":
                if current_visit is None:
                    current_visit = {}
                    visits.append(current_visit)
                if value in current_visit:
                    raise ValueError(f"duplicate/misplaced role at line {line_number}")
                current_role = value
                current_visit[current_role] = {"meta": {}, "values": None}
            elif key == "values_hex":
                if current_visit is None or current_role is None:
                    raise ValueError(f"values without role at line {line_number}")
                current_visit[current_role]["values"] = np.fromiter(
                    (float.fromhex(item) for item in value.split(",")), dtype=np.float32
                )
            elif current_visit is None:
                metadata[key] = value
            elif current_role is not None:
                current_visit[current_role]["meta"][key] = value
    return metadata, visits


def validate(model: Path, trace: Path, residual_trace: Path, mix_trace: Path) -> dict:
    if sha256_file(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse_roles(trace, "inkling-ffn-stack-capture-v1")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("source/prompt mismatch")
    if (
        metadata.get("graph_index") != "11"
        or metadata.get("state_slot") != "11"
        or metadata.get("state_count") != "3"
    ):
        raise ValueError("visit/state count mismatch")
    if not math.isclose(
        float(metadata.get("rms_epsilon", "nan")), RMS_EPSILON, rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("RMS epsilon mismatch")
    if len(visits) != 1:
        raise ValueError("expected exactly one stack capture")
    tensors = visits[0]
    expected_roles = {"normalized_state_stack"}
    for index in range(STATE_COUNT):
        expected_roles.update({f"state_{index}_input", f"state_{index}_normalized"})
    if set(tensors) != expected_roles:
        raise ValueError("captured state roles differ")

    metrics = []
    normalized_states = []
    for index in range(STATE_COUNT):
        raw_record = tensors[f"state_{index}_input"]
        normalized_record = tensors[f"state_{index}_normalized"]
        raw = raw_record["values"]
        normalized = normalized_record["values"]
        if raw_record["meta"].get("type") != "f32" or tuple(
            map(int, raw_record["meta"].get("shape", "").split(","))
        ) != (EMBEDDING, TOKENS, 1, 1):
            raise ValueError(f"raw source type/shape differs at concat position {index}")
        if normalized_record["meta"].get("type") != "f32" or tuple(
            map(int, normalized_record["meta"].get("shape", "").split(","))
        ) != (EMBEDDING, 1, TOKENS, 1):
            raise ValueError(f"normalized type/shape differs at concat position {index}")
        if (
            raw is None
            or normalized is None
            or raw.size != EMBEDDING * TOKENS
            or normalized.size != EMBEDDING * TOKENS
        ):
            raise ValueError(f"state element count differs at concat position {index}")
        raw_by_token = raw.reshape(TOKENS, EMBEDDING).astype(np.float64)
        expected = raw_by_token / np.sqrt(
            np.mean(raw_by_token * raw_by_token, axis=1, keepdims=True) + RMS_EPSILON
        )
        actual = normalized.reshape(TOKENS, EMBEDDING).astype(np.float64)
        max_error = float(np.max(np.abs(actual - expected)))
        if max_error > RMS_TOLERANCE:
            raise AssertionError(f"RMS state {index} mismatch: {max_error} > {RMS_TOLERANCE}")
        normalized_states.append(normalized.reshape(TOKENS, EMBEDDING))
        metrics.append(
            {
                "concat_position": index,
                "elements": int(actual.size),
                "max_abs_error": max_error,
                "tolerance": RMS_TOLERANCE,
            }
        )

    expected_stack = np.stack(normalized_states, axis=1).reshape(-1)
    stack_record = tensors["normalized_state_stack"]
    actual_stack = stack_record["values"]
    if stack_record["meta"].get("type") != "f32" or tuple(
        map(int, stack_record["meta"].get("shape", "").split(","))
    ) != (EMBEDDING, STATE_COUNT, TOKENS, 1):
        raise ValueError("normalized stack type/shape differs")
    if actual_stack is None or actual_stack.size != EMBEDDING * STATE_COUNT * TOKENS:
        raise ValueError("normalized stack element count differs")
    if actual_stack.tobytes() != expected_stack.tobytes():
        error = float(
            np.max(np.abs(actual_stack.astype(np.float64) - expected_stack.astype(np.float64)))
        )
        raise AssertionError(f"state concat is not bitwise source-order concat: max error {error}")

    residual_metadata, residual_visits = parse_roles(
        residual_trace, "inkling-ffn-residual-capture-v1"
    )
    if (
        residual_metadata.get("source_revision") != SOURCE_REVISION
        or residual_metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("residual source/prompt mismatch")
    if len(residual_visits) != 3 or "ffn_inp" not in residual_visits[0]:
        raise ValueError("P1.218 FFN input trace mismatch")
    if (
        tensors["state_2_input"]["values"].tobytes()
        != residual_visits[0]["ffn_inp"]["values"].tobytes()
    ):
        raise ValueError("current FFN input differs from P1.218 validated residual output")

    mix_metadata, mix_visits = parse_roles(mix_trace, "inkling-ffn-mix-capture-v1")
    if mix_metadata.get("source_revision") != SOURCE_REVISION or len(mix_visits) != 1:
        raise ValueError("P1.221 mix trace mismatch")
    if (
        tensors["normalized_state_stack"]["values"].tobytes()
        != mix_visits[0]["normalized_state_stack"]["values"].tobytes()
    ):
        raise ValueError("stack differs from the exact P1.221 downstream capture")

    return {
        "task": "P1.222",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "visit": {"graph_index": 11, "state_slot": 11, "tokens": TOKENS, "states": STATE_COUNT},
        "reference": "independent F64 RMS normalization with epsilon 1e-6; concatenation compared bitwise",
        "states": metrics,
        "normalized_stack_elements": int(actual_stack.size),
        "normalized_stack_bitwise_equal_to_three_source_order_norm_outputs": True,
        "current_ffn_input_bitwise_equal_to_p1_218_residual_output": True,
        "stack_bitwise_equal_to_p1_221_downstream_capture": True,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--residual-trace", type=Path, required=True)
    parser.add_argument("--mix-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.residual_trace, args.mix_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS three RMS-normalized states and concat; bitwise bridge to P1.218/P1.221")


if __name__ == "__main__":
    main()
