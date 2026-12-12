#!/usr/bin/env python3
"""Audit raw source order for the three-state main FFN residual mix."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from audit_inkling_controller_message import load_catalog
from verify_inkling_ffn_multivisit_mix import MODEL_SHA256, REVISION, parse

TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"
SLOTS = ("29", "41")
WIDTH = 2304
TOKENS = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, trace: Path) -> dict:
    source_root = root / "build/p1-165-upstream"
    source_paths = {
        "inkling2.cpp": source_root / "src/models/inkling2.cpp",
        "inkling2-loop.cpp": source_root / "src/models/inkling2-loop.cpp",
    }
    revision = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != REVISION:
        raise ValueError(f"pinned source revision differs: {revision}")
    source = {name: path.read_text() for name, path in source_paths.items()}
    required = (
        "ggml_tensor * llama_model_inkling2::graph::mix_stack(",
        "ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f)",
        "res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);",
        "ggml_tensor * states = mix_stack({cur});",
        "states = ggml_concat(ctx0, mix_stack(blocks), states, 1);",
        "mix(blocks, cur, layer.ffn_res_query)",
    )
    if any(snippet not in source["inkling2.cpp"] for snippet in required):
        raise AssertionError("pinned main FFN mix source contract differs")
    if sha256(trace) != TRACE_SHA256:
        raise ValueError("P1.263 control trace hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-control-capture-v2")
    if (
        metadata.get("source_revision") != REVISION
        or metadata.get("prompt_token_count") != str(TOKENS)
        or metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
    ):
        raise ValueError("P1.263 trace identity differs")
    visit_results = {}
    for slot in SLOTS:
        stack = visits[slot]["normalized_state_stack"]
        if (
            stack["meta"].get("shape") != f"{WIDTH},3,{TOKENS},1"
            or stack["values"].size != WIDTH * 3 * TOKENS
        ):
            raise ValueError(f"main FFN mix stack shape differs at slot {slot}")
        visit_results[slot] = {
            "normalized_stack_shape": [WIDTH, 3, TOKENS, 1],
            "state_count": 3,
            "state_0": "the later block tensor (blocks[-1])",
            "state_1": "the earlier block tensor (blocks[-2])",
            "state_2": "current layer state (cur)",
            "normalization": "RMSNorm(epsilon=1e-6) independently per state",
        }

    catalog = load_catalog(root)
    query = catalog.get("blk.11.ffn_res_query.weight")
    if (query.ggml_type_id, query.rank, query.shape, query.byte_size) != (
        0,
        1,
        (WIDTH,),
        WIDTH * 4,
    ):
        raise ValueError("main FFN residual query descriptor differs")
    return {
        "task": "P1.292",
        "model_sha256": MODEL_SHA256,
        "source_revision": REVISION,
        "source_files": {name: {"sha256": sha256(path)} for name, path in source_paths.items()},
        "trace_sha256": TRACE_SHA256,
        "visits": visit_results,
        "catalog_bound_query": {
            "name": query.name,
            "ggml_type_id": query.ggml_type_id,
            "rank": query.rank,
            "shape": list(query.shape),
            "byte_size": query.byte_size,
            "offset": query.offset,
        },
        "raw_state_connector": {
            "state_count": 3,
            "target_shape": [WIDTH, 1, TOKENS, 1],
            "epsilon": 1e-6,
            "next_task": "P1.293 capture the three raw main FFN mix states and validate C RMS reconstruction",
        },
        "full_runtime_claim": False,
        "gpu_claim": False,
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
    print("PASS pinned main FFN mix source order, three-state trace and catalog query")


if __name__ == "__main__":
    main()
