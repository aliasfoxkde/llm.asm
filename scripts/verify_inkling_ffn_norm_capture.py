#!/usr/bin/env python3
"""Validate post-control FFN RMS normalization at Inkling core state slots."""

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
SLOTS = ("11", "29", "41")
EMBEDDING = 2304
TOKENS = 8
ELEMENTS = EMBEDDING * TOKENS
EPSILON = 1e-6
TOLERANCE = 5e-4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def parse(path: Path, expected_format: str) -> tuple[dict[str, str], dict[str, dict]]:
    metadata: dict[str, str] = {}
    visits: dict[str, dict] = {}
    slot: str | None = None
    role: str | None = None
    with open_text(path) as stream:
        if next(stream, "").rstrip("\n") != f"format\t{expected_format}":
            raise ValueError(f"trace format mismatch: {path}")
        for line_number, line in enumerate(stream, 2):
            if line.rstrip("\n") == "visit_end":
                slot, role = None, None
                continue
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed line {line_number}: {path}")
            if key == "visit":
                slot, role = value, None
                if slot in visits:
                    raise ValueError(f"duplicate visit {slot}")
                visits[slot] = {"meta": {}, "roles": {}}
            elif slot is None:
                metadata[key] = value
            elif key == "role":
                role = value
                if role in visits[slot]["roles"]:
                    raise ValueError(f"duplicate role {role} at slot {slot}")
                visits[slot]["roles"][role] = {"meta": {}, "values": None}
            elif key == "values_hex":
                if role is None:
                    raise ValueError(f"values without role at line {line_number}")
                visits[slot]["roles"][role]["values"] = np.fromiter(
                    (float.fromhex(item) for item in value.split(",")), dtype=np.float32
                )
            elif role is None:
                visits[slot]["meta"][key] = value
            else:
                visits[slot]["roles"][role]["meta"][key] = value
    return metadata, visits


def validate(model: Path, trace: Path, control_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-norm-capture-v1")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("source or prompt mismatch")
    if metadata.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("state-slot mapping differs")

    metrics = []
    for slot in SLOTS:
        visit = visits[slot]
        if visit["meta"].get("norm_node") != f"norm-{slot}":
            raise ValueError(f"norm callback differs at slot {slot}")
        if not math.isclose(
            float(visit["meta"].get("rms_epsilon", "nan")), EPSILON, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"RMS epsilon differs at slot {slot}")
        if set(visit["roles"]) != {"norm_input", "norm_output"}:
            raise ValueError(f"norm role set differs at slot {slot}")
        records = visit["roles"]
        expected_ops = {"norm_input": None, "norm_output": "RMS_NORM"}
        arrays = {}
        for role, record in records.items():
            meta = record["meta"]
            if meta.get("type") != "f32" or meta.get("shape") != "2304,8,1,1":
                raise ValueError(f"{role} type/shape differs at slot {slot}")
            if expected_ops[role] is not None and meta.get("op") != expected_ops[role]:
                raise ValueError(f"{role} operation differs at slot {slot}")
            values = record["values"]
            if values is None or values.size != ELEMENTS:
                raise ValueError(f"{role} element count differs at slot {slot}")
            arrays[role] = values

        raw = arrays["norm_input"].reshape(TOKENS, EMBEDDING).astype(np.float64)
        expected = raw / np.sqrt(np.mean(raw * raw, axis=1, keepdims=True) + EPSILON)
        actual = arrays["norm_output"].reshape(TOKENS, EMBEDDING).astype(np.float64)
        error = float(np.max(np.abs(actual - expected)))
        if error > TOLERANCE:
            raise AssertionError(f"RMS output mismatch at slot {slot}: {error} > {TOLERANCE}")
        metrics.append(
            {
                "state_slot": int(slot),
                "elements": ELEMENTS,
                "max_abs_error_vs_f64_rms": error,
                "tolerance": TOLERANCE,
            }
        )

    control_meta, control_visits = parse(control_trace, "inkling-ffn-control-capture-v1")
    if control_meta.get("source_revision") != SOURCE_REVISION or set(control_visits) != {
        "29",
        "41",
    }:
        raise ValueError("P1.223 trace pin/slot set differs")
    bridges = []
    for slot in ("29", "41"):
        if control_visits[slot]["meta"].get("norm_node") != f"norm-{slot}":
            raise ValueError(f"P1.223 norm mapping differs at slot {slot}")
        roles = control_visits[slot]["roles"]
        captured_control = roles.get("control_output")
        captured_input = visits[slot]["roles"]["norm_input"]
        if captured_control is None or captured_control["values"] is None:
            raise ValueError(f"P1.223 control output missing at slot {slot}")
        if captured_control["values"].tobytes() != captured_input["values"].tobytes():
            raise AssertionError(f"norm input differs from captured control output at slot {slot}")
        bridges.append(
            {"state_slot": int(slot), "control_output_bitwise_equal_to_norm_input": True}
        )

    return {
        "task": "P1.225",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "F64 RMS over embedding dimension with epsilon 1e-6; P1.223 control output bridged bitwise to later norm inputs",
        "slots": metrics,
        "later_control_input_bridges": bridges,
        "learned_norm_weight_application_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.control_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS post-control FFN RMS at slots 11/29/41; control inputs bridge bitwise")


if __name__ == "__main__":
    main()
