#!/usr/bin/env python3
"""Audit the captured MoE route boundary and select its next connector."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_topk_capture import MODEL_SHA256, SOURCE_REVISION, parse

SLOTS = ("11", "29", "41")
TOPK_SHA256 = "550941e39181f1ce839f3a21b68580217b7531749c83d1a51406ed0c5298b2c0"
EXPERTS = 128
TOKENS = 8
TOP_K = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_scores(scores: np.ndarray) -> dict:
    rows = np.asarray(scores, dtype=np.float32).reshape(TOKENS, EXPERTS)
    if not np.isfinite(rows).all():
        raise ValueError("router score contains a non-finite value")
    gaps = np.diff(np.sort(rows, axis=1), axis=1)
    if np.any(gaps == 0):
        raise ValueError("tied router scores need an explicit stable tie policy")
    margins = np.partition(rows, EXPERTS - TOP_K, axis=1)
    return {
        "tokens": TOKENS,
        "experts": EXPERTS,
        "top_k": TOP_K,
        "score_ties": 0,
        "minimum_adjacent_score_gap": float(gaps.min()),
        "minimum_topk_boundary_margin": float((margins[:, -TOP_K] - margins[:, -TOP_K - 1]).min()),
    }


def audit(root: Path, trace: Path) -> dict:
    if sha256(trace) != TOPK_SHA256:
        raise ValueError("P1.231 top-k trace hash mismatch")
    metadata, visits = parse(trace)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != str(TOKENS)
        or metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
    ):
        raise ValueError("P1.231 top-k trace identity differs")

    source_root = root / "build/p1-165-upstream"
    graph_path = source_root / "src/llama-graph.cpp"
    ggml_path = source_root / "ggml/src/ggml.c"
    cpu_path = source_root / "ggml/src/ggml-cpu/ops.cpp"
    graph, ggml, cpu = (path.read_text() for path in (graph_path, ggml_path, cpu_path))
    required = (
        "selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used)",
        'cb(selected_experts, "ffn_moe_topk", il)',
        "ggml_argsort(ctx, a, GGML_SORT_ORDER_DESC)",
        "return data[a] > data[b];",
    )
    if (
        required[0] not in graph
        or required[1] not in graph
        or required[2] not in ggml
        or required[3] not in cpu
    ):
        raise AssertionError("pinned router top-k source contract differs")

    results = {}
    for slot in SLOTS:
        scores = visits[slot]["roles"]["biased_scores"]["values"]
        selected = visits[slot]["roles"]["selected_experts"]["values"]
        if scores.size != TOKENS * EXPERTS or selected.size != TOKENS * TOP_K:
            raise ValueError(f"route tensor dimensions differ at slot {slot}")
        summary = summarize_scores(scores)
        rows = scores.reshape(TOKENS, EXPERTS)
        expected = np.argsort(-rows, axis=1, kind="stable")[:, :TOP_K]
        actual = selected.reshape(TOKENS, TOP_K)
        if not np.array_equal(expected, actual):
            raise AssertionError(f"descending top-k differs at slot {slot}")
        summary["selected_ids_match_descending_order"] = True
        results[slot] = summary

    return {
        "task": "P1.295",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "trace_sha256": TOPK_SHA256,
        "source_files": {
            path.name: {"sha256": sha256(path)} for path in (graph_path, ggml_path, cpu_path)
        },
        "visits": results,
        "finding": "Router expert IDs are a deterministic descending top-8 of the biased F32 score rows for these captured visits; all scores are distinct, so tie policy does not affect this evidence.",
        "next_task": "P1.296 — implement baseline-safe CPU top-k over computed biased scores and compare all selected IDs against the pinned reference.",
        "full_runtime_claim": False,
        "gpu_claim": False,
        "performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS remaining router inputs audited; top-k is next")


if __name__ == "__main__":
    main()
