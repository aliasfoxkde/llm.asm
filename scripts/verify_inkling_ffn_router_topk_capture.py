#!/usr/bin/env python3
"""Validate layer-11 Inkling router top-k indices against captured biased scores."""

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
EXPERTS = 128
TOP_K = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse(
    path: Path, format_name: str = "inkling-ffn-router-topk-capture-v1"
) -> tuple[dict[str, str], dict[str, dict]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: dict[str, dict] = {}
    slot: str | None = None
    role: str | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != f"format\t{format_name}":
            raise ValueError(f"top-k trace format mismatch: {path}")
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
            elif key == "visit_end":
                slot, role = None, None
            elif slot is None:
                metadata[key] = value
            elif key == "role":
                role = value
                visits[slot]["roles"][role] = {"meta": {}, "values": None}
            elif key in ("values_hex", "values_i32"):
                if role is None:
                    raise ValueError(f"values without role at line {line_number}")
                if key == "values_hex":
                    parsed = np.fromiter(
                        (float.fromhex(item) for item in value.split(",")), dtype=np.float32
                    )
                else:
                    parsed = np.fromiter((int(item) for item in value.split(",")), dtype=np.int32)
                visits[slot]["roles"][role]["values"] = parsed
            elif role is None:
                visits[slot]["meta"][key] = value
            else:
                visits[slot]["roles"][role]["meta"][key] = value
    return metadata, visits


def validate_ids(scores: np.ndarray, selected: np.ndarray) -> dict:
    scores = np.asarray(scores, dtype=np.float32).reshape(8, EXPERTS)
    selected = np.asarray(selected, dtype=np.int32).reshape(8, TOP_K)
    if not np.isfinite(scores).all():
        raise ValueError("biased router scores contain non-finite values")
    if ((selected < 0) | (selected >= EXPERTS)).any():
        raise ValueError("selected expert index is out of range")
    minimum_margin = float("inf")
    for token, (row, ids) in enumerate(zip(scores, selected, strict=True)):
        if len({int(item) for item in ids}) != TOP_K:
            raise ValueError(f"duplicate expert index at token {token}")
        selected_scores = row[ids]
        if np.any(selected_scores[1:] > selected_scores[:-1]):
            raise ValueError(f"selected expert scores are not descending at token {token}")
        outside = np.ones(EXPERTS, dtype=bool)
        outside[ids] = False
        margin = float(np.min(selected_scores) - np.max(row[outside]))
        if margin < 0:
            raise ValueError(f"selection is not a valid top-{TOP_K} set at token {token}")
        minimum_margin = min(minimum_margin, margin)
    return {
        "tokens": 8,
        "experts": EXPERTS,
        "top_k": TOP_K,
        "minimum_selected_vs_unselected_margin": minimum_margin,
        "selected_score_order": "nonincreasing; ties allowed",
    }


def validate(model: Path, trace: Path, biased_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace)
    biased_metadata, biased_visits = parse_biased(biased_trace)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("source/prompt pin mismatch")
    if metadata.get("state_slots") != ",".join(SLOTS) or set(visits) != set(SLOTS):
        raise ValueError("top-k visit slots differ")
    if metadata.get("expert_count") != str(EXPERTS) or metadata.get("top_k") != str(TOP_K):
        raise ValueError("expert count or top-k pin differs")
    if (
        biased_metadata.get("source_revision") != SOURCE_REVISION
        or biased_metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("P1.230 source/prompt pin mismatch")
    if set(biased_visits) != set(SLOTS):
        raise ValueError("P1.230 visit slots differ")
    results = []
    for slot in SLOTS:
        visit, prior = visits[slot], biased_visits[slot]
        if set(visit["roles"]) != {"biased_scores", "selected_experts"}:
            raise ValueError(f"top-k capture roles differ at slot {slot}")
        scores = visit["roles"]["biased_scores"]
        selected = visit["roles"]["selected_experts"]
        if (
            scores["meta"].get("node_name"),
            scores["meta"].get("op"),
            scores["meta"].get("type"),
            scores["meta"].get("shape"),
        ) != (f"ffn_moe_probs_biased-{slot}", "ADD", "f32", "128,8,1,1"):
            raise ValueError(f"biased score contract differs at slot {slot}")
        if (
            selected["meta"].get("node_name"),
            selected["meta"].get("type"),
            selected["meta"].get("shape"),
        ) != (f"ffn_moe_topk-{slot}", "i32", "8,8,1,1"):
            raise ValueError(f"selected index contract differs at slot {slot}")
        if (
            selected["meta"].get("argsort_input_node") != f"ffn_moe_probs_biased-{slot}"
            or selected["meta"].get("argsort_order") != "DESC"
        ):
            raise ValueError(f"top-k graph ancestry differs at slot {slot}")
        if scores["values"] is None or selected["values"] is None:
            raise ValueError(f"top-k values missing at slot {slot}")
        prior_scores = prior["roles"]["biased_scores"]["values"]
        if scores["values"].tobytes() != prior_scores.tobytes():
            raise ValueError(f"P1.230 biased scores differ at slot {slot}")
        result = validate_ids(scores["values"], selected["values"])
        result["state_slot"] = int(slot)
        results.append(result)
    return {
        "task": "P1.231",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "pinned upstream descending GGML argsort_top_k of P1.230 biased F32 scores",
        "visits": results,
        "expert_ffn_validated": False,
        "full_runtime_claim": False,
    }


def parse_biased(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    """Read P1.230's trace and return only the pinned biased-score records."""
    from verify_inkling_ffn_router_bias_capture import parse as parse_bias_trace

    metadata, visits = parse_bias_trace(path, "inkling-ffn-router-bias-capture-v1")
    for slot, visit in visits.items():
        record = visit["roles"].get("biased_scores")
        if record is None:
            raise ValueError(f"P1.230 biased score missing at slot {slot}")
    return metadata, visits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--biased-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.biased_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS router top-k selection at slots 11/29/41")


if __name__ == "__main__":
    main()
