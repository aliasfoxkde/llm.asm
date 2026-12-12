#!/usr/bin/env python3
"""Validate expert-selection bias addition to Inkling router probabilities."""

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
TOLERANCE = 1e-7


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


def validate(model: Path, trace: Path, probabilities_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-router-bias-capture-v1")
    probs_meta, probs_visits = parse(probabilities_trace, "inkling-ffn-router-probs-capture-v1")
    for pin in (metadata, probs_meta):
        if pin.get("source_revision") != SOURCE_REVISION or pin.get("prompt_token_count") != "8":
            raise ValueError("source/prompt pin mismatch")
    if (
        metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
        or set(probs_visits) != set(SLOTS)
    ):
        raise ValueError("router bias visit slots differ")

    results = []
    for slot in SLOTS:
        visit = visits[slot]
        probability_visit = probs_visits[slot]
        if (
            visit["meta"].get("probabilities_node") != f"ffn_moe_probs-{slot}"
            or visit["meta"].get("biased_node") != f"ffn_moe_probs_biased-{slot}"
        ):
            raise ValueError(f"bias callback names differ at slot {slot}")
        if set(visit["roles"]) != {"probabilities", "selection_bias", "biased_scores"}:
            raise ValueError(f"bias capture roles differ at slot {slot}")
        probabilities, bias, actual = (
            visit["roles"][key] for key in ("probabilities", "selection_bias", "biased_scores")
        )
        expected_contracts = {
            "probabilities": ("UNARY", "f32", "128,8,1,1"),
            "selection_bias": ("NONE", "f32", "128,1,1,1"),
            "biased_scores": ("ADD", "f32", "128,8,1,1"),
        }
        for role, record in visit["roles"].items():
            meta = record["meta"]
            if (meta.get("op"), meta.get("type"), meta.get("shape")) != expected_contracts[role]:
                raise ValueError(f"{role} op/type/shape differs at slot {slot}")
            if record["values"] is None:
                raise ValueError(f"{role} values missing at slot {slot}")
        if probabilities["meta"].get("unary_op") != "SIGMOID":
            raise ValueError(f"probability source is not sigmoid at slot {slot}")
        if bias["meta"].get("node_name") != "blk.11.exp_probs_b.bias":
            raise ValueError(f"expert selection bias tensor differs at slot {slot}")
        prior = probability_visit["roles"]["router_probabilities"]["values"]
        if probabilities["values"].tobytes() != prior.tobytes():
            raise ValueError(f"P1.229 probability values differ at slot {slot}")

        p = probabilities["values"].reshape(8, 128)
        b = bias["values"].reshape(1, 128)
        expected = (p + b).astype(np.float32).reshape(-1)
        output = actual["values"]
        error = float(np.max(np.abs(output.astype(np.float64) - expected.astype(np.float64))))
        bitwise = output.tobytes() == expected.tobytes()
        if error > TOLERANCE:
            raise AssertionError(
                f"selection-bias addition mismatch at slot {slot}: {error} > {TOLERANCE}"
            )
        results.append(
            {
                "state_slot": int(slot),
                "biased_score_elements": 1024,
                "selection_bias_elements": 128,
                "max_abs_error_vs_f32_add": error,
                "bitwise_equal_to_f32_probability_plus_bias": bitwise,
                "tolerance": TOLERANCE,
            }
        )
    return {
        "task": "P1.230",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "F32 broadcast addition of P1.229 sigmoid probabilities and blk.11.exp_probs_b",
        "visits": results,
        "top_k_selection_validated": False,
        "expert_ffn_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--probabilities-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.probabilities_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS router selection bias addition at slots 11/29/41")


if __name__ == "__main__":
    main()
