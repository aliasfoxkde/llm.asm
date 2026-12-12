#!/usr/bin/env python3
"""Validate captured Inkling MoE router logits against an F64 reference."""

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
INPUTS = 2304
EXPERTS = 128
TOKENS = 8
TOLERANCE = 1e-5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse(
    path: Path, format_name: str, with_values: bool
) -> tuple[dict[str, str], dict[str, dict]]:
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
                if not with_values or role is None:
                    raise ValueError(f"unexpected values at line {line_number}")
                visits[slot]["roles"][role]["values"] = np.fromiter(
                    (float.fromhex(item) for item in value.split(",")), dtype=np.float32
                )
            elif role is None:
                visits[slot]["meta"][key] = value
            else:
                visits[slot]["roles"][role]["meta"][key] = value
    return metadata, visits


def validate(model: Path, trace: Path, audit_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-router-capture-v1", True)
    audit_meta, audit_visits = parse(audit_trace, "inkling-ffn-router-input-audit-v1", False)
    for pin in (metadata, audit_meta):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get("prompt_token_count") != "8":
            raise ValueError("source/prompt pin mismatch")
    if (
        metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
        or set(audit_visits) != set(SLOTS)
    ):
        raise ValueError("router visit slots differ")

    results = []
    for slot in SLOTS:
        visit = visits[slot]
        audit = audit_visits[slot]
        if visit["meta"].get("norm_node") != f"norm-{slot}":
            raise ValueError(f"norm callback differs at slot {slot}")
        if visit["meta"].get("activation_pointer_matches_norm_weight_mul") != "true":
            raise ValueError(f"same-run pointer bridge missing at slot {slot}")
        roles = visit["roles"]
        if set(roles) != {"router_weight", "router_activation", "router_logits"}:
            raise ValueError(f"router tensor roles differ at slot {slot}")
        weight, activation, logits = (
            roles[key] for key in ("router_weight", "router_activation", "router_logits")
        )
        contracts = {
            "router_weight": ("NONE", "f32", "2304,128,1,1"),
            "router_activation": ("MUL", "f32", "2304,8,1,1"),
            "router_logits": ("MUL_MAT", "f32", "128,8,1,1"),
        }
        for role, record in roles.items():
            if (
                record["meta"].get("op"),
                record["meta"].get("type"),
                record["meta"].get("shape"),
            ) != contracts[role]:
                raise ValueError(f"{role} op/type/shape differs at slot {slot}")
            if record["values"] is None:
                raise ValueError(f"{role} values missing at slot {slot}")
        if visit["meta"].get("router_weight_name") != "blk.11.ffn_gate_inp.weight":
            raise ValueError(f"router weight name differs at slot {slot}")
        if activation["meta"].get("node_name") != audit["meta"].get("activation_node"):
            raise ValueError(f"activation graph label differs from P1.227 at slot {slot}")
        if weight["meta"].get("node_name") != "blk.11.ffn_gate_inp.weight":
            raise ValueError(f"captured gate weight name differs at slot {slot}")

        w = weight["values"].astype(np.float64).reshape(EXPERTS, INPUTS)
        x = activation["values"].astype(np.float64).reshape(TOKENS, INPUTS)
        actual = logits["values"].astype(np.float64).reshape(TOKENS, EXPERTS)
        expected = x @ w.T
        max_error = float(np.max(np.abs(actual - expected)))
        if max_error > TOLERANCE:
            raise AssertionError(
                f"router logits mismatch at slot {slot}: {max_error} > {TOLERANCE}"
            )
        results.append(
            {
                "state_slot": int(slot),
                "logits": TOKENS * EXPERTS,
                "input_elements": TOKENS * INPUTS,
                "router_weight_elements": EXPERTS * INPUTS,
                "max_abs_error_vs_f64_dot": max_error,
                "tolerance": TOLERANCE,
            }
        )
    return {
        "task": "P1.228",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "F64 dense dot product using captured F32 router weights and activations",
        "visits": results,
        "expert_selection_validated": False,
        "expert_ffn_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--audit-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.audit_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS all 128x8 router logits against independent F64 dot products")


if __name__ == "__main__":
    main()
