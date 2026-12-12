#!/usr/bin/env python3
"""Verify later-pass Inkling FFN control arithmetic against captured F32 operands."""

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
SLOTS = ("29", "41")
ROLES = (
    "mixed_cur",
    "forget_gate",
    "gain_gate",
    "message",
    "forget_times_cur",
    "cur_minus_forget_cur",
    "gain_times_message",
    "control_output",
)
SHAPE = (2304, 8, 1, 1)
ELEMENTS = math.prod(SHAPE)
TOLERANCE = 2e-5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_trace(path: Path) -> tuple[dict[str, str], dict[str, dict[str, dict]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: dict[str, dict[str, dict]] = {}
    current_slot: str | None = None
    current_role: str | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-ffn-control-capture-v1":
            raise ValueError("trace format mismatch")
        for line_number, line in enumerate(stream, 2):
            if line.rstrip("\n") == "visit_end":
                if current_slot is None:
                    raise ValueError(f"visit_end outside visit at line {line_number}")
                current_slot = None
                current_role = None
                continue
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed line {line_number}")
            if key == "visit":
                if value in visits:
                    raise ValueError(f"duplicate visit at line {line_number}")
                current_slot = value
                visits[current_slot] = {}
                current_role = None
            elif key == "role":
                if current_slot is None or value in visits[current_slot]:
                    raise ValueError(f"misplaced/duplicate role at line {line_number}")
                current_role = value
                visits[current_slot][current_role] = {"meta": {}, "values": None}
            elif key == "values_hex":
                if current_slot is None or current_role is None:
                    raise ValueError(f"values without role at line {line_number}")
                visits[current_slot][current_role]["values"] = np.fromiter(
                    (float.fromhex(item) for item in value.split(",")), dtype=np.float32
                )
            elif current_slot is None:
                metadata[key] = value
            elif current_role is None:
                visits[current_slot].setdefault("_meta", {})[key] = value
            else:
                visits[current_slot][current_role]["meta"][key] = value
    return metadata, visits


def require_record(visit: dict[str, dict], role: str) -> dict:
    if role not in visit:
        raise ValueError(f"missing captured role {role}")
    record = visit[role]
    if record["values"] is None:
        raise ValueError(f"missing values for {role}")
    if record["meta"].get("type") != "f32":
        raise ValueError(f"{role} is not F32")
    if tuple(map(int, record["meta"].get("shape", "").split(","))) != SHAPE:
        raise ValueError(f"{role} shape differs")
    if record["values"].size != ELEMENTS:
        raise ValueError(f"{role} element count differs")
    return record


def validate(model: Path, trace: Path) -> dict:
    if sha256_file(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse_trace(trace)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("source/prompt mismatch")
    if metadata.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("state-slot mapping differs")

    summaries = []
    for slot in SLOTS:
        visit = visits[slot]
        if set(visit) - {"_meta"} != set(ROLES):
            raise ValueError(f"captured role set differs at slot {slot}")
        if visit.get("_meta", {}).get("norm_node") != f"norm-{slot}":
            raise ValueError(f"norm callback differs at slot {slot}")
        records = {role: require_record(visit, role) for role in ROLES}
        op_expectations = {
            "mixed_cur": ("RESHAPE", "none"),
            "forget_gate": ("UNARY", "TANH"),
            "gain_gate": ("UNARY", "TANH"),
            "message": ("RESHAPE", "none"),
            "forget_times_cur": ("MUL", "none"),
            "cur_minus_forget_cur": ("SUB", "none"),
            "gain_times_message": ("MUL", "none"),
            "control_output": ("ADD", "none"),
        }
        for role, (operation, unary) in op_expectations.items():
            meta = records[role]["meta"]
            if meta.get("op") != operation or meta.get("unary_op") != unary:
                raise ValueError(f"{role} op contract differs at slot {slot}")

        cur = records["mixed_cur"]["values"]
        forget = records["forget_gate"]["values"]
        gain = records["gain_gate"]["values"]
        message = records["message"]["values"]
        expected_forget_product = (forget * cur).astype(np.float32)
        expected_sub = (cur - expected_forget_product).astype(np.float32)
        expected_gain_product = (gain * message).astype(np.float32)
        expected_output_f32 = (expected_sub + expected_gain_product).astype(np.float32)
        expected_output_f64 = cur.astype(np.float64) - forget.astype(np.float64) * cur.astype(
            np.float64
        )
        expected_output_f64 += gain.astype(np.float64) * message.astype(np.float64)

        comparisons = {
            "forget_times_cur": expected_forget_product,
            "cur_minus_forget_cur": expected_sub,
            "gain_times_message": expected_gain_product,
            "control_output": expected_output_f32,
        }
        errors = {}
        bitwise = {}
        for role, expected in comparisons.items():
            actual = records[role]["values"]
            errors[role] = float(
                np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))
            )
            bitwise[role] = actual.tobytes() == expected.tobytes()
            if errors[role] > TOLERANCE:
                raise AssertionError(
                    f"{role} mismatch at slot {slot}: {errors[role]} > {TOLERANCE}"
                )
        actual_output = records["control_output"]["values"].astype(np.float64)
        output_error_f64 = float(np.max(np.abs(actual_output - expected_output_f64)))
        summaries.append(
            {
                "state_slot": int(slot),
                "elements": ELEMENTS,
                "f32_reference_max_abs_error": errors["control_output"],
                "f64_formula_max_abs_error": output_error_f64,
                "tolerance": TOLERANCE,
                "intermediate_and_output_bitwise_equal": bitwise,
            }
        )

    return {
        "task": "P1.223",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "control_output = (cur - tanh(forget_logits)*cur) + tanh(gain_logits)*message; captured F32 gates and explicit F32 operation rounding",
        "slots": summaries,
        "full_runtime_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS later-pass FFN control arithmetic at slots 29/41")


if __name__ == "__main__":
    main()
