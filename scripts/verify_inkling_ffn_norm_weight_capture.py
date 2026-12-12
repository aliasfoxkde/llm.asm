#!/usr/bin/env python3
"""Validate the learned FFN norm-weight multiply at layer-11 core visits."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SLOTS = ("11", "29", "41")
SHAPE = "2304,8,1,1"
WEIGHT_SHAPE = "2304,1,1,1"
ELEMENTS = 2304 * 8
TOLERANCE = 2e-5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse(path: Path, format_name: str) -> tuple[dict[str, str], dict[str, dict]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: dict[str, dict] = {}
    slot: str | None = None
    role: str | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != f"format\t{format_name}":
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


def validate(model: Path, trace: Path, norm_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-norm-weight-capture-v1")
    norm_meta, norm_visits = parse(norm_trace, "inkling-ffn-norm-capture-v1")
    for pin in (metadata, norm_meta):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get("prompt_token_count") != "8":
            raise ValueError("source/prompt pin mismatch")
    if (
        metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
        or set(norm_visits) != set(SLOTS)
    ):
        raise ValueError("state-slot mapping differs")

    results = []
    for slot in SLOTS:
        visit = visits[slot]
        norm_visit = norm_visits[slot]
        if (
            visit["meta"].get("norm_node") != f"norm-{slot}"
            or norm_visit["meta"].get("norm_node") != f"norm-{slot}"
        ):
            raise ValueError(f"norm callback mapping differs at slot {slot}")
        if visit["meta"].get("weight_name") != "blk.11.ffn_norm.weight":
            raise ValueError(f"learned norm weight name differs at slot {slot}")
        if set(visit["roles"]) != {"norm_weight", "weighted_output"}:
            raise ValueError(f"captured norm-weight role set differs at slot {slot}")
        weight_record = visit["roles"]["norm_weight"]
        output_record = visit["roles"]["weighted_output"]
        norm_record = norm_visit["roles"].get("norm_output")
        if norm_record is None or norm_record["values"] is None:
            raise ValueError(f"P1.225 RMS output missing at slot {slot}")
        if (
            weight_record["meta"].get("type") != "f32"
            or weight_record["meta"].get("shape") != WEIGHT_SHAPE
        ):
            raise ValueError(f"norm weight contract differs at slot {slot}")
        if (
            output_record["meta"].get("type") != "f32"
            or output_record["meta"].get("shape") != SHAPE
            or output_record["meta"].get("op") != "MUL"
        ):
            raise ValueError(f"weighted output contract differs at slot {slot}")
        weight = weight_record["values"]
        actual = output_record["values"]
        normalized = norm_record["values"]
        if (
            weight is None
            or weight.size != 2304
            or actual is None
            or actual.size != ELEMENTS
            or normalized.size != ELEMENTS
        ):
            raise ValueError(f"element count differs at slot {slot}")

        norm_matrix = normalized.reshape(8, 2304)
        expected_f32 = (norm_matrix * weight.reshape(1, 2304)).astype(np.float32).reshape(-1)
        actual_flat = actual.reshape(-1)
        bitwise = expected_f32.tobytes() == actual_flat.tobytes()
        error = float(
            np.max(np.abs(actual_flat.astype(np.float64) - expected_f32.astype(np.float64)))
        )
        if error > TOLERANCE:
            raise AssertionError(
                f"norm-weight multiply mismatch at slot {slot}: {error} > {TOLERANCE}"
            )
        results.append(
            {
                "state_slot": int(slot),
                "elements": ELEMENTS,
                "f32_reference_max_abs_error": error,
                "bitwise_equal_to_f32_elementwise_product": bitwise,
                "tolerance": TOLERANCE,
            }
        )

    return {
        "task": "P1.226",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "captured P1.225 RMS output multiplied by blk.11.ffn_norm.weight with F32 rounding",
        "slots": results,
        "ffn_or_expert_execution_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--norm-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.norm_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS learned FFN norm-weight multiply at slots 11/29/41")


if __name__ == "__main__":
    main()
