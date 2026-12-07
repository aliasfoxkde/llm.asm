#!/usr/bin/env python3
"""Verify the source-defined layer-0 attn_out to ffn_inp callback join."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verify_inkling_layer0_post_conv import parse_capture, tensor

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
CONTEXT_SOURCE_SHA256 = (
    "f9cf3ba07ea190fad164e02d0518882274844cffb6aead52a0a79741615fc626"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--post-conv-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--context-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from pinned Inkling fixture")
    model_source_hash = digest(args.model_graph_source)
    context_source_hash = digest(args.context_source)
    if (
        model_source_hash != MODEL_SOURCE_SHA256
        or context_source_hash != CONTEXT_SOURCE_SHA256
    ):
        raise ValueError("pinned upstream source file identity differs")

    graph_source = args.model_graph_source.read_text()
    context_source = args.context_source.read_text()
    required_graph_fragments = (
        'cb(cur, "attn_out", il);',
        "if (ip % hparams.attn_res_block_size == 0) {",
        "blocks.push_back(inpSA);",
        "cur = ggml_add(ctx0, inpSA, cur);",
        "ggml_tensor * ffn_inp = cur;",
        'cb(ffn_inp, "ffn_inp", il);',
    )
    if (
        any(fragment not in graph_source for fragment in required_graph_fragments)
        or 'ggml_format_name(cur, "%s-%d", name, il);' not in context_source
    ):
        raise ValueError(
            "pinned source no longer defines the audited callback/residual branch"
        )

    metadata, stages = parse_capture(args.capture)
    prior = json.loads(args.post_conv_validation.read_text())
    capture_hash = digest(args.capture)
    if (
        prior.get("task") != "P1.369"
        or prior.get("capture_sha256") != capture_hash
        or prior.get("model_sha256") != args.model_sha256
        or prior.get("source_revision") != SOURCE_REVISION
    ):
        raise ValueError("P1.369 post-convolution capture identity differs")
    if (
        metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
        or metadata.get("visit") != "0"
        or metadata.get("slot") != "0"
        or metadata.get("attn_out_node") != "ffn_inp-0"
    ):
        raise ValueError("corrected prompt/state slot or named ffn_inp output differs")
    attn_out = tensor(stages, "attn_out", (2304, 8, 1, 1)).reshape(8, 2304)
    attn_out_sha256 = hashlib.sha256(
        attn_out.astype("<f4", copy=False).tobytes()
    ).hexdigest()

    result = {
        "task": "P1.372",
        "result": "PASS layer-0 attn_out and ffn_inp are the same graph tensor",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": model_source_hash,
        "context_source_sha256": context_source_hash,
        "capture_sha256": capture_hash,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "visit_index": 0,
        "state_slot": 0,
        "attn_out_node_final_name": "ffn_inp-0",
        "same_tensor_source_proof": "cur is passed to attn_out callback; block-start branch pushes inpSA without changing cur; ffn_inp is assigned cur and passed to callback",
        "block_start_branch_selected_for_layer_index": 0,
        "residual_add_branch_selected": False,
        "attn_out_elements": int(attn_out.size),
        "attn_out_sha256": attn_out_sha256,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.372; layer-0 attn_out and ffn_inp share the same source tensor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
