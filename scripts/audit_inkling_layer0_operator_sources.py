#!/usr/bin/env python3
"""Audit layer-0 attention and FFN sources and model tensor contracts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from verify_inkling_control_projection_capture import parse

SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
LAYER0_CAPTURE_SHA256 = "60ba7642133a1a737877bde76ffe0171f5f47d66dc0005fca30c984d4b8e5f2a"
INVENTORY_SHA256 = "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39"
LAYER0_TENSORS = {
    "blk.0.attn_gate.weight": ([2304, 3072], "Q5_K"),
    "blk.0.attn_k.weight": ([2304, 1024], "Q5_K"),
    "blk.0.attn_k_conv.weight": ([4, 1024], "F32"),
    "blk.0.attn_norm.weight": ([2304], "F32"),
    "blk.0.attn_output.weight": ([3072, 2304], "Q6_K"),
    "blk.0.attn_post_conv.weight": ([4, 2304], "F32"),
    "blk.0.attn_q.weight": ([2304, 3072], "Q4_K"),
    "blk.0.attn_q_clip.weight": ([128, 24], "F32"),
    "blk.0.attn_rel.weight": ([2304, 384], "BF16"),
    "blk.0.attn_rel_bias.weight": ([16, 1024], "F32"),
    "blk.0.attn_rel_clip.weight": ([16, 24], "F32"),
    "blk.0.attn_sink_proj.weight": ([2304, 24], "BF16"),
    "blk.0.attn_v.weight": ([2304, 1024], "Q5_K"),
    "blk.0.attn_v_conv.weight": ([4, 1024], "F32"),
    "blk.0.ffn_down_exps.weight": ([1152, 2304, 128], "Q2_0"),
    "blk.0.ffn_gate_inp.weight": ([2304, 128], "F32"),
    "blk.0.ffn_gate_up_exps.weight": ([2304, 2304, 128], "IQ1_S"),
    "blk.0.ffn_norm.weight": ([2304], "F32"),
    "blk.0.ffn_post_conv.weight": ([4, 2304], "F32"),
    "blk.0.ffn_res_query.weight": ([2304], "F32"),
}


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
    start = source.index("ggml_tensor * llama_model_inkling2::graph::build_layer")
    end = source.index("void llama_model_inkling2::graph::build_output", start)
    layer_source = source[start:end]
    anchors = (
        "ggml_tensor * inpSA = cur;",
        "inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);",
        "ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);",
        "ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,",
        "ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,",
        "ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);",
        "cur = build_attn(inp,",
        "cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, inputs[0])));",
        "cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv,",
        'cb(cur, "attn_out", il);',
        "if (ip % hparams.attn_res_block_size == 0) {",
        "blocks.push_back(inpSA);",
        "ggml_tensor * ffn_inp = cur;",
        "cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);",
        "cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);",
        "cur = build_moe_ffn(cur,",
        "cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);",
        'cb(cur, "ffn_out", il);',
        "cur = ggml_add(ctx0, ffn_inp, cur);",
        'cb(cur, "l_out", il);',
    )
    positions = [layer_source.index(anchor) for anchor in anchors]
    if positions != sorted(positions):
        raise AssertionError("layer-0 attention/FFN anchors are out of source order")

    capture_path = evidence / "2026-12-06-p1-329-layer0-operands.tsv.gz"
    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    for path, expected in (
        (capture_path, LAYER0_CAPTURE_SHA256),
        (inventory_path, INVENTORY_SHA256),
    ):
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"pinned evidence missing or hash differs: {path.name}")

    capture_meta, visits = parse(capture_path)
    inventory = json.loads(inventory_path.read_text())
    tensors = {item["name"]: item for item in inventory["tensors"]}
    for name, (shape, type_name) in LAYER0_TENSORS.items():
        actual = tensors.get(name, {})
        if actual.get("shape") != shape or actual.get("type_name") != type_name:
            raise ValueError(f"layer-0 tensor contract differs: {name}")
    if (
        capture_meta.get("format") != "inkling-ffn-layer0-raw-operands-v1"
        or capture_meta.get("source_revision") != SOURCE_REVISION
        or capture_meta.get("state_slots") != "29,41"
        or set(visits) != {"29", "41"}
    ):
        raise ValueError("layer-0 capture identity differs")
    for slot in ("29", "41"):
        contract = visits[slot].get("layer0_output_contract", {})
        if (
            contract.get("node_name") != "l_out-0"
            or contract.get("op") != "ADD"
            or contract.get("source0_name") != "ffn_inp-0"
            or contract.get("source1_name") != "ffn_out-0"
        ):
            raise ValueError(f"layer-0 output producer contract differs at slot {slot}")

    return {
        "task": "P1.331",
        "source_revision": revision,
        "source_file_sha256": sha256(source_path),
        "model_sha256": MODEL_SHA256,
        "capture_sha256": LAYER0_CAPTURE_SHA256,
        "source_order_verified": True,
        "attention_path": [
            "attn_norm",
            "Q/K/V projections",
            "K/V short convolution",
            "relative projection and table/sink",
            "attention",
            "attention gate",
            "output projection",
            "post-attention convolution",
        ],
        "ffn_path": [
            "block-state mix",
            "ffn RMSNorm",
            "router and selected experts",
            "post-FFN convolution",
            "residual ADD to ffn_inp-0",
        ],
        "layer0_tensor_contracts_verified": len(LAYER0_TENSORS),
        "capture_contract": {
            "ffn_input": {
                key: value
                for key, value in visits["29"]["ffn_input"].items()
                if key != "values_hex"
            },
            "ffn_output": {
                key: value
                for key, value in visits["29"]["ffn_output"].items()
                if key != "values_hex"
            },
            "slots": [29, 41],
        },
        "next_minimal_work": "audit token embedding to layer-0 attention input and trace the first bounded attention operator",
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
    print("PASS P1.331 layer-0 attention/FFN source audit")


if __name__ == "__main__":
    main()
