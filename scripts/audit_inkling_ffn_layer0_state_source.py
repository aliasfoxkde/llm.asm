#!/usr/bin/env python3
"""Audit pinned source and capture lineage for Inkling's layer-0 state."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from verify_inkling_control_projection_capture import parse

SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
LAYER1_CAPTURE_SHA256 = "fce6a2daad09858ececc7e011290b25494db233d5fbefce4d8db5b45944ba1eb"
INVENTORY_SHA256 = "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(upstream: Path, evidence: Path) -> dict:
    revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"pinned upstream revision differs: {revision}")

    source_path = upstream / "src/models/inkling2.cpp"
    source = source_path.read_text()
    start = source.index("ggml_tensor * llama_model_inkling2::graph::build_inputs")
    end = source.index("ggml_tensor * llama_model_inkling2::graph::build_layer", start)
    input_source = source[start:end]
    input_anchors = (
        "ggml_tensor * cur = build_inp_embd(model.tok_embd);",
        "cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);",
        "return cur;",
    )
    input_positions = [input_source.index(anchor) for anchor in input_anchors]
    if input_positions != sorted(input_positions):
        raise AssertionError("embedding input source anchors are out of order")

    layer_start = source.index("ggml_tensor * llama_model_inkling2::graph::build_layer")
    layer_end = source.index("void llama_model_inkling2::graph::build_output", layer_start)
    layer_source = source[layer_start:layer_end]
    layer_anchors = (
        "ggml_tensor * inpSA = cur;",
        "cur = build_attn(",
        'cb(cur, "attn_out", il);',
        "if (ip % hparams.attn_res_block_size == 0) {",
        "blocks.push_back(inpSA);",
        "cur = ggml_add(ctx0, inpSA, cur);",
        "ggml_tensor * ffn_inp = cur;",
        'cb(cur, "ffn_out", il);',
        "cur = ggml_add(ctx0, ffn_inp, cur);",
        'cb(cur, "l_out", il);',
    )
    positions = [layer_source.index(anchor) for anchor in layer_anchors]
    if positions != sorted(positions):
        raise AssertionError("layer-0 block and residual source anchors are out of order")

    capture_path = evidence / "2026-12-06-p1-326-layer1-operands.tsv.gz"
    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    for path, expected in (
        (capture_path, LAYER1_CAPTURE_SHA256),
        (inventory_path, INVENTORY_SHA256),
    ):
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"pinned evidence missing or hash differs: {path.name}")

    capture_meta, visits = parse(capture_path)
    metadata = json.loads(inventory_path.read_text())["metadata"]
    tensor_inventory = json.loads(inventory_path.read_text())["tensors"]
    tensor_map = {tensor["name"]: tensor for tensor in tensor_inventory}
    token_embedding = tensor_map.get("token_embd.weight", {})
    block_size = metadata.get("inkling2_loop.attn_res.block_size")
    pattern = metadata["inkling2_loop.attention.sliding_window_pattern"]
    if (
        capture_meta.get("format") != "inkling-ffn-layer1-raw-operands-v1"
        or capture_meta.get("source_revision") != SOURCE_REVISION
        or capture_meta.get("state_slots") != "29,41"
        or block_size != 6
        or pattern[0] is not True
        or 0 % block_size != 0
        or token_embedding.get("shape") != [2304, 201024]
        or token_embedding.get("type_name") != "BF16"
        or set(visits) != {"29", "41"}
    ):
        raise ValueError("layer-0 source, embedding, or capture metadata differs")

    records = [visits[slot].get("prior_l_out", {}) for slot in ("29", "41")]
    for record in records:
        if (
            record.get("node_name") != "l_out-0"
            or record.get("op") != "ADD"
            or record.get("type") != "f32"
            or record.get("shape") != "2304,8,1,1"
            or record.get("source0_name") != "ffn_inp-0"
            or record.get("source1_name") != "ffn_out-0"
        ):
            raise ValueError("captured l_out-0 producer contract differs")
    if records[0]["values_hex"] != records[1]["values_hex"]:
        raise ValueError("l_out-0 differs between recurrent validation slots")

    return {
        "task": "P1.328",
        "source_revision": revision,
        "source_file_sha256": sha256(source_path),
        "model_sha256": MODEL_SHA256,
        "capture_sha256": LAYER1_CAPTURE_SHA256,
        "layer_index": 0,
        "attention_is_sliding_window": True,
        "attn_res_block_size": block_size,
        "token_embedding": {
            "tensor": "token_embd.weight",
            "type": token_embedding["type_name"],
            "shape": token_embedding["shape"],
            "normalized_for_token_input": True,
        },
        "block_boundary": {
            "attention_residual_add": False,
            "initial_attention_input_pushed_to_block_state": True,
            "ffn_input_is_attention_output": True,
        },
        "captured_l_out_0": {
            "node": "l_out-0",
            "op": "ADD",
            "source0": "ffn_inp-0",
            "source1": "ffn_out-0",
            "slots": [29, 41],
            "bitwise_static_across_slots": True,
        },
        "source_equation": {
            "ffn_inp_0": "attn_out-0 (new residual-block boundary)",
            "l_out_0": "ffn_inp-0 + ffn_out-0",
            "sequential_f32_reconstruction": "attn_out-0 + ffn_out-0",
            "embedding_path": "token_embd.weight -> build_inp_embd -> optional token RMSNorm -> layer-0 attention input and block-state list",
        },
        "next_minimal_capture": ["ffn_inp-0", "ffn_out-0"],
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("build/p1-165-upstream"))
    parser.add_argument("--evidence", type=Path, default=Path("docs/history/evidence"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.upstream, args.evidence)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.328 layer-0 input/residual source audit")


if __name__ == "__main__":
    main()
