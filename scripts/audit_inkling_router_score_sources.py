#!/usr/bin/env python3
"""Audit source, activation, and model-tensor lineage for Inkling router scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from audit_inkling_controller_message import load_catalog
from verify_inkling_control_projection_capture import load_catalog_payloads
from verify_inkling_ffn_router_capture import (
    EXPERTS,
    INPUTS,
    MODEL_SHA256,
    SOURCE_REVISION,
    TOKENS,
    parse,
)

TRACE_SHA256 = "1239dea637233dbe3cbad00d369e46a490d7cdece9affbdeed45a2407926430b"
SLOTS = ("11", "29", "41")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, model: Path, trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("pinned model hash mismatch")
    if sha256(trace) != TRACE_SHA256:
        raise ValueError("P1.228 router trace hash mismatch")
    upstream = root / "build/p1-165-upstream"
    graph_path = upstream / "src/llama-graph.cpp"
    revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"pinned source revision differs: {revision}")
    graph = graph_path.read_text()
    required = (
        "logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]",
        'cb(logits, "ffn_moe_logits", il);',
        "probs = ggml_sigmoid(ctx0, logits);",
        "selection_probs = ggml_add(ctx0, probs, exp_probs_b);",
    )
    if any(snippet not in graph for snippet in required):
        raise AssertionError("pinned router score source contract differs")

    catalog = load_catalog(root)
    descriptor = catalog.get("blk.11.ffn_gate_inp.weight")
    if (descriptor.ggml_type_id, descriptor.rank, descriptor.shape, descriptor.byte_size) != (
        0,
        2,
        (INPUTS, EXPERTS),
        INPUTS * EXPERTS * 4,
    ):
        raise ValueError("router matrix catalog descriptor differs")
    payload, payload_metadata = load_catalog_payloads(
        model, {"blk.11.ffn_gate_inp.weight": (INPUTS, EXPERTS)}
    )["blk.11.ffn_gate_inp.weight"]
    metadata, visits = parse(trace, "inkling-ffn-router-capture-v1", True)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != str(TOKENS)
        or set(visits) != set(SLOTS)
    ):
        raise ValueError("P1.228 trace identity differs")

    result_visits = []
    for slot in SLOTS:
        roles = visits[slot]["roles"]
        weight, activation, logits = (
            roles[name] for name in ("router_weight", "router_activation", "router_logits")
        )
        if weight["values"].reshape(EXPERTS, INPUTS).tobytes() != payload.tobytes():
            raise AssertionError(f"catalog router weight differs from capture at slot {slot}")
        if (
            weight["meta"].get("shape") != f"{INPUTS},{EXPERTS},1,1"
            or activation["meta"].get("shape") != f"{INPUTS},{TOKENS},1,1"
            or logits["meta"].get("shape") != f"{EXPERTS},{TOKENS},1,1"
            or activation["meta"].get("op") != "MUL"
            or logits["meta"].get("op") != "MUL_MAT"
            or visits[slot]["meta"].get("activation_pointer_matches_norm_weight_mul") != "true"
        ):
            raise ValueError(f"router activation/score tensor contract differs at slot {slot}")
        result_visits.append(
            {
                "state_slot": int(slot),
                "activation_elements": INPUTS * TOKENS,
                "logit_elements": EXPERTS * TOKENS,
                "activation_is_norm_weight_output": True,
                "catalog_weight_matches_capture": True,
            }
        )

    return {
        "task": "P1.298",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "router_source_sha256": sha256(graph_path),
        "router_trace_sha256": TRACE_SHA256,
        "catalog_weight": payload_metadata,
        "visits": result_visits,
        "finding": "Router scores are build_lora_mm(gate_inp, cur); the F32 catalog matrix exactly matches the callback tensor, and the input is the learned FFN norm-weight output at each captured visit.",
        "next_task": "P1.299 — compute router logits from the computed FFN activation and catalog-bound matrix, compare against captured logits, and characterize numeric drift before deriving probabilities or biased scores.",
        "full_runtime_claim": False,
        "gpu_claim": False,
        "performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.model, args.trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS router score source, activation edge, and catalog payload audited")


if __name__ == "__main__":
    main()
