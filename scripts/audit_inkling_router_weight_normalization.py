#!/usr/bin/env python3
"""Audit pinned GGML router-weight normalization semantics and captures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_topk_capture import parse
from verify_inkling_ffn_router_weights_capture import MODEL_SHA256, SOURCE_REVISION

SLOTS = ("11", "29", "41")
EXPECTED_FILES = {
    "src/models/inkling2.cpp": ("hparams.expert_weights_norm_eps = 1e-20f;",),
    "src/llama-graph.cpp": (
        "ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights);",
        "weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);",
        "weights = ggml_div(ctx0, weights, weights_sum);",
    ),
    "ggml/src/ggml-cpu/ops.cpp": (
        "ggml_vec_sum_f32(ne00, &row_sum, src_row);",
        "ggml_vec_mad1_f32(nc, y, x, s, b);",
    ),
    "ggml/src/ggml-cpu/vec.h": (
        "ggml_float sum = 0.0;",
        "sum += (ggml_float)x[i];",
        "*s = (float)sum;",
        "y[i] = x[i]*s + b;",
    ),
    "ggml/src/ggml-cpu/binary-ops.cpp": ("return a / b;",),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_sources(root: Path) -> dict:
    if not root.is_dir():
        raise FileNotFoundError(f"upstream source checkout is missing: {root}")
    revision = (
        __import__("subprocess")
        .run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
    )
    if revision != SOURCE_REVISION:
        raise ValueError(f"upstream revision mismatch: {revision}")
    files = {}
    for relative, anchors in EXPECTED_FILES.items():
        path = root / relative
        source = path.read_text()
        absent = [anchor for anchor in anchors if anchor not in source]
        if absent:
            raise ValueError(f"pinned source semantics changed in {relative}: {absent}")
        files[relative] = {"sha256": sha256(path), "anchors_verified": len(anchors)}
    return {
        "revision": revision,
        "files": files,
        "contract": {
            "sum": "sequential double accumulator over F32 inputs, cast once to F32",
            "epsilon": "F32 scale+bias: sum * 1.0f + 1e-20f",
            "division": "F32 selected weight divided by F32 denominator",
            "accelerate": "not enabled in the pinned Linux build; Accelerate path has separate reduction semantics",
        },
    }


def validate(root: Path, model: Path, norm_trace: Path, gather_trace: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model SHA-256 mismatch")
    sources = audit_sources(root)
    norm_meta, norm_visits = parse(norm_trace, "inkling-ffn-router-weight-norm-capture-v1")
    gather_meta, gather_visits = parse(gather_trace, "inkling-ffn-router-weights-capture-v1")
    for metadata in (norm_meta, gather_meta):
        if (
            metadata.get("source_revision") != SOURCE_REVISION
            or metadata.get("prompt_token_count") != "8"
        ):
            raise ValueError("capture source/prompt pin mismatch")
    if norm_meta.get("state_slots") != ",".join(SLOTS):
        raise ValueError("normalization slots mismatch")
    results = []
    for slot in SLOTS:
        visit = norm_visits[slot]
        if visit["meta"].get("epsilon") != "1e-20":
            raise ValueError(f"epsilon mismatch at state slot {slot}")
        roles = visit["roles"]
        if set(roles) != {
            "selected_weights",
            "weight_sum",
            "weight_denominator",
            "normalized_weights",
        }:
            raise ValueError(f"capture roles mismatch at state slot {slot}")
        weights = roles["selected_weights"]["values"].astype(np.float32).reshape(8, 8)
        sums = roles["weight_sum"]["values"].astype(np.float32).reshape(8)
        denominators = roles["weight_denominator"]["values"].astype(np.float32).reshape(8)
        normalized = roles["normalized_weights"]["values"].astype(np.float32).reshape(8, 8)
        if not all(np.isfinite(x).all() for x in (weights, sums, denominators, normalized)):
            raise ValueError(f"non-finite capture at state slot {slot}")

        # The pinned vec.h reduction accumulates in double and rounds once to F32.
        expected_sums = np.sum(weights.astype(np.float64), axis=1, dtype=np.float64).astype(
            np.float32
        )
        if not np.array_equal(sums.view(np.uint32), expected_sums.view(np.uint32)):
            raise AssertionError(f"pinned double-accumulate sum differs bitwise at slot {slot}")
        # Scale/bias is explicitly x * s + b; preserve each F32 rounding step.
        expected_denominators = (sums * np.float32(1.0) + np.float32(1e-20)).astype(np.float32)
        if not np.array_equal(denominators.view(np.uint32), expected_denominators.view(np.uint32)):
            raise AssertionError(f"F32 epsilon denominator differs bitwise at slot {slot}")
        expected_normalized = (weights / denominators[:, None]).astype(np.float32)
        if not np.array_equal(normalized.view(np.uint32), expected_normalized.view(np.uint32)):
            raise AssertionError(f"F32 division differs bitwise at slot {slot}")
        gathered = gather_visits[slot]["roles"]["gathered_weights"]["values"].astype(np.float32)
        if not np.array_equal(
            weights.reshape(-1).view(np.uint32), gathered.reshape(-1).view(np.uint32)
        ):
            raise AssertionError(f"P1.232 gather differs bitwise at slot {slot}")
        results.append(
            {
                "state_slot": int(slot),
                "selected_values": int(weights.size),
                "sum_values": int(sums.size),
                "sum_bitwise_match": True,
                "denominator_bitwise_match": True,
                "division_bitwise_match": True,
                "p1_232_gather_bitwise_match": True,
            }
        )
    return {
        "task": "P1.304",
        "model_sha256": MODEL_SHA256,
        "source": sources,
        "capture_sha256": {"p1_233": sha256(norm_trace), "p1_232": sha256(gather_trace)},
        "visits": results,
        "kernel_implemented": False,
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("build/p1-165-upstream"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--norm-trace",
        type=Path,
        default=Path("docs/history/evidence/2026-12-06-p1-233-norm.tsv.gz"),
    )
    parser.add_argument(
        "--gather-trace",
        type=Path,
        default=Path("docs/history/evidence/2026-12-06-p1-232-weights.tsv.gz"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.upstream, args.model, args.norm_trace, args.gather_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.304 pinned source and bitwise SUM_ROWS/SCALE/DIV audit at slots 11/29/41")


if __name__ == "__main__":
    main()
