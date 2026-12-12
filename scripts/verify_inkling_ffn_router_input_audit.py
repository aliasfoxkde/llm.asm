#!/usr/bin/env python3
"""Verify the normalized FFN activation reaches the pinned MoE router."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SLOTS = ("11", "29", "41")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: dict[str, dict[str, str]] = {}
    slot: str | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-ffn-router-input-audit-v1":
            raise ValueError("router audit format mismatch")
        for line_number, line in enumerate(stream, 2):
            if line.rstrip("\n") == "visit_end":
                slot = None
                continue
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed line {line_number}")
            if key == "visit":
                slot = value
                if slot in visits:
                    raise ValueError(f"duplicate visit {slot}")
                visits[slot] = {}
            elif slot is None:
                metadata[key] = value
            else:
                visits[slot][key] = value
    return metadata, visits


def validate(model: Path, trace: Path, weighted_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace)
    weighted_meta, weighted_visits = parse_weighted(weighted_trace)
    for pin in (metadata, weighted_meta):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get("prompt_token_count") != "8":
            raise ValueError("source/prompt pin mismatch")
    if metadata.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("router visit slots differ")
    if set(weighted_visits) != set(SLOTS):
        raise ValueError("norm-weight capture slots differ")

    results = []
    for slot in SLOTS:
        visit = visits[slot]
        weight_visit = weighted_visits[slot]
        if visit.get("norm_node") != f"norm-{slot}":
            raise ValueError(f"norm callback differs at slot {slot}")
        expected_activation = weight_visit["roles"]["weighted_output"]["node_name"]
        if visit.get("activation_node") != expected_activation:
            raise ValueError(f"activation node label differs at slot {slot}")
        if visit.get("activation_op") != "MUL" or visit.get("activation_type") != "f32":
            raise ValueError(f"router activation op/type differs at slot {slot}")
        if tuple(map(int, visit.get("activation_shape", "").split(","))) != (2304, 8, 1, 1):
            raise ValueError(f"router activation shape differs at slot {slot}")
        if (
            visit.get("router_op") != "MUL_MAT"
            or visit.get("router_weight_name") != "blk.11.ffn_gate_inp.weight"
        ):
            raise ValueError(f"router projection contract differs at slot {slot}")
        router_shape = tuple(map(int, visit.get("router_shape", "").split(",")))
        if len(router_shape) != 4 or router_shape[0] <= 0 or router_shape[1] != 8:
            raise ValueError(f"router logits shape differs at slot {slot}")
        if visit.get("activation_pointer_matches_norm_weight_mul") != "true":
            raise ValueError(f"same-run activation pointer bridge missing at slot {slot}")
        results.append(
            {
                "state_slot": int(slot),
                "norm_weighted_activation_node": expected_activation,
                "router_weight": visit["router_weight_name"],
                "router_logits_shape": router_shape,
                "same_run_activation_pointer_bridge": True,
            }
        )
    return {
        "task": "P1.227",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "evidence": "same-run pointer check from learned norm-weight MUL to router MUL_MAT activation; cross-run label checked against P1.226",
        "visits": results,
        "router_arithmetic_validated": False,
        "expert_execution_validated": False,
        "full_runtime_claim": False,
    }


def parse_weighted(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: dict[str, dict] = {}
    slot: str | None = None
    role: str | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-ffn-norm-weight-capture-v1":
            raise ValueError("norm-weight trace format mismatch")
        for line_number, line in enumerate(stream, 2):
            if line.rstrip("\n") == "visit_end":
                slot, role = None, None
                continue
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed norm-weight line {line_number}")
            if key == "visit":
                slot, role = value, None
                visits[slot] = {"roles": {}}
            elif slot is None:
                metadata[key] = value
            elif key == "role":
                role = value
                visits[slot]["roles"][role] = {}
            elif role is not None:
                visits[slot]["roles"][role][key] = value
            else:
                visits[slot][key] = value
    return metadata, visits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--weighted-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.weighted_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS normalized FFN activation reaches MoE router at slots 11/29/41")


if __name__ == "__main__":
    main()
