#!/usr/bin/env python3
"""Validate Inkling router sigmoid probabilities from captured logits."""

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
ELEMENTS = 128 * 8
TOLERANCE = 5e-7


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


def validate(model: Path, trace: Path, logits_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-router-probs-capture-v1")
    logits_meta, logits_visits = parse(logits_trace, "inkling-ffn-router-capture-v1")
    for pin in (metadata, logits_meta):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get("prompt_token_count") != "8":
            raise ValueError("source/prompt pin mismatch")
    if (
        metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
        or set(logits_visits) != set(SLOTS)
    ):
        raise ValueError("router visit slots differ")

    results = []
    for slot in SLOTS:
        visit = visits[slot]
        if (
            visit["meta"].get("logits_node") != f"ffn_moe_logits-{slot}"
            or visit["meta"].get("probabilities_node") != f"ffn_moe_probs-{slot}"
        ):
            raise ValueError(f"router callback names differ at slot {slot}")
        roles = visit["roles"]
        if set(roles) != {"router_logits", "router_probabilities"}:
            raise ValueError(f"router tensor role set differs at slot {slot}")
        logits = roles["router_logits"]
        probabilities = roles["router_probabilities"]
        for role, record, operation in (
            ("logits", logits, "MUL_MAT"),
            ("probabilities", probabilities, "UNARY"),
        ):
            if (
                record["meta"].get("op"),
                record["meta"].get("type"),
                record["meta"].get("shape"),
            ) != (operation, "f32", "128,8,1,1"):
                raise ValueError(f"router {role} op/type/shape differs at slot {slot}")
            if record["values"] is None or record["values"].size != ELEMENTS:
                raise ValueError(f"router {role} element count differs at slot {slot}")
        if probabilities["meta"].get("unary_op") != "SIGMOID":
            raise ValueError(f"router probability unary operation differs at slot {slot}")

        prior_logits = logits_visits[slot]["roles"]["router_logits"]["values"]
        if logits["values"].tobytes() != prior_logits.tobytes():
            raise ValueError(f"P1.228 router logits differ at slot {slot}")
        x = logits["values"].astype(np.float64)
        expected = np.empty_like(x)
        nonnegative = x >= 0
        expected[nonnegative] = 1.0 / (1.0 + np.exp(-x[nonnegative]))
        exp_x = np.exp(x[~nonnegative])
        expected[~nonnegative] = exp_x / (1.0 + exp_x)
        actual = probabilities["values"].astype(np.float64)
        error = float(np.max(np.abs(actual - expected)))
        if error > TOLERANCE:
            raise AssertionError(f"router sigmoid mismatch at slot {slot}: {error} > {TOLERANCE}")
        if np.any(actual < 0.0) or np.any(actual > 1.0):
            raise AssertionError(f"router sigmoid range invalid at slot {slot}")
        results.append(
            {
                "state_slot": int(slot),
                "probability_elements": ELEMENTS,
                "max_abs_error_vs_f64_sigmoid": error,
                "tolerance": TOLERANCE,
                "probabilities_within_unit_interval": True,
            }
        )
    return {
        "task": "P1.229",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "stable F64 sigmoid of P1.228 captured F32 router logits",
        "visits": results,
        "selection_bias_and_top_k_validated": False,
        "expert_ffn_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--logits-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.logits_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS router sigmoid probabilities at slots 11/29/41")


if __name__ == "__main__":
    main()
