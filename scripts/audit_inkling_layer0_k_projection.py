#!/usr/bin/env python3
"""Pin the layer-0 K projection source contract before capturing its operands."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
INVENTORY_SHA256 = "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39"
TENSOR = {
    "name": "blk.0.attn_k.weight",
    "shape": [2304, 1024],
    "type_id": 13,
    "type_name": "Q5_K",
    "offset": 1261612160,
    "byte_size": 1622016,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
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
    source_hash = sha256(source_path)
    if source_hash != SOURCE_SHA256:
        raise ValueError("pinned Inkling source file SHA-256 differs")
    source = source_path.read_text()
    start = source.index("ggml_tensor * llama_model_inkling2::graph::build_layer")
    end = source.index("void llama_model_inkling2::graph::build_output", start)
    layer = source[start:end]
    required = (
        "if (is_swa && messages) {",
        "inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);",
        "} else if (is_swa) {",
        "inputs[1] = inputs[2] = inputs[0];",
        "inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);",
        "ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,",
        "is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);",
        "Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,",
        'cb(Kcur, "Kcur", il);',
    )
    positions = [layer.index(anchor) for anchor in required]
    if positions != sorted(positions):
        raise AssertionError("layer-0 K projection/convolution/clip/callback source order differs")
    # The Q projection callback is before the standalone K matmul in the graph.
    q_position = layer.index("ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);")
    k_position = layer.index(
        "ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,"
    )
    if q_position >= k_position:
        raise AssertionError("layer-0 Q/K projection ordering differs")

    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    if sha256(inventory_path) != INVENTORY_SHA256:
        raise ValueError("pinned GGUF tensor inventory hash differs")
    inventory = json.loads(inventory_path.read_text())
    actual = next((item for item in inventory["tensors"] if item["name"] == TENSOR["name"]), None)
    if actual is None or any(
        actual.get(key) != value for key, value in TENSOR.items() if key != "name"
    ):
        raise ValueError("layer-0 K tensor metadata differs from pinned GGUF catalog")
    metadata = inventory["metadata"]
    if (
        metadata.get("inkling2_loop.embedding_length") != 2304
        or set(metadata.get("inkling2_loop.attention.head_count_kv", [])) != {8}
        or metadata.get("inkling2_loop.attention.key_length") != 128
    ):
        raise ValueError("model dimensions do not support the expected K reshape contract")
    swa_pattern = metadata.get("inkling2_loop.attention.sliding_window_pattern", [])
    if not swa_pattern or swa_pattern[0] is not True:
        raise ValueError(
            "the pinned model no longer identifies layer 0 as sliding-window attention"
        )

    blocks_per_row = 2304 // 256
    q5_k_block_bytes = 176
    derived_bytes = blocks_per_row * q5_k_block_bytes * 1024
    if derived_bytes != TENSOR["byte_size"]:
        raise ValueError("Q5_K row dimensions do not account for the complete tensor payload")
    return {
        "task": "P1.334",
        "source_revision": revision,
        "source_file_sha256": source_hash,
        "model_sha256": MODEL_SHA256,
        "inventory_sha256": INVENTORY_SHA256,
        "source_expression": "convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv, ...)",
        "projection_tensor": TENSOR,
        "projection_input": {
            "type": "F32",
            "shape": [2304, 8],
            "producer_for_layer0_swa_without_messages": "RMSNorm(layer.attn_norm); K input aliases Q input",
            "producer_for_layer0_swa_with_messages": "RMSNorm(layer.attn_norm) applied to the distinct K control input",
            "producer_for_non_swa_layers": "RMSNorm(layer.attn_k_inp_norm)",
        },
        "projection_output_before_convolution": {"type": "F32", "shape": [1024, 8]},
        "kcur_after_convolution_before_reshape": {"type": "F32", "shape": [1024, 8]},
        "kcur_callback_after_reshape": {"type": "F32", "shape": [128, 8, 8]},
        "q5_k_blocks_per_row": blocks_per_row,
        "q5_k_block_bytes": q5_k_block_bytes,
        "derived_tensor_bytes": derived_bytes,
        "projection_precedes_convolution_and_kcur_callback": True,
        "layer0_is_sliding_window": True,
        "next_capture_contract": "capture actual K matrix input and raw blk.0.attn_k.weight MUL_MAT output before K convolution; verify which SWA normalization branch produced input",
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("build/p1-165-upstream"))
    parser.add_argument("--evidence", type=Path, default=ROOT / "docs/history/evidence")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.upstream, args.evidence)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.334 pinned layer-0 K projection source and Q5_K tensor contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
