#!/usr/bin/env python3
"""Pin the layer-0 V projection source and tensor contract before capture."""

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
TENSORS = {
    "blk.0.attn_v.weight": {
        "shape": [2304, 1024],
        "type_id": 13,
        "type_name": "Q5_K",
        "offset": 1275043456,
        "byte_size": 1622016,
    },
    "blk.0.attn_v_conv.weight": {
        "shape": [4, 1024],
        "type_id": 0,
        "type_name": "F32",
        "offset": 1276665472,
        "byte_size": 16384,
    },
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
    anchors = (
        "if (is_swa && messages) {",
        "inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);",
        "} else if (is_swa) {",
        "inputs[1] = inputs[2] = inputs[0];",
        "inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);",
        "ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,",
        "is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);",
        "Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);",
        'cb(Vcur, "Vcur", il);',
    )
    positions = [layer.index(anchor) for anchor in anchors]
    if positions != sorted(positions):
        raise AssertionError(
            "layer-0 V norm/projection/convolution/RMS/callback source order differs"
        )

    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    if sha256(inventory_path) != INVENTORY_SHA256:
        raise ValueError("pinned GGUF tensor inventory hash differs")
    inventory = json.loads(inventory_path.read_text())
    tensors = {item["name"]: item for item in inventory["tensors"]}
    for name, expected in TENSORS.items():
        actual = tensors.get(name)
        if actual is None or any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"layer-0 V tensor contract differs: {name}")
    absent = ("blk.0.attn_v_conv_proj.weight", "blk.0.attn_v_inp_norm.weight")
    if any(name in tensors for name in absent):
        raise ValueError(
            "SWA layer-0 V unexpectedly contains full-attention projection/normalization tensors"
        )
    metadata = inventory["metadata"]
    if (
        metadata.get("inkling2_loop.embedding_length") != 2304
        or set(metadata.get("inkling2_loop.attention.head_count_kv", [])) != {8}
        or metadata.get("inkling2_loop.attention.value_length") != 128
        or metadata.get("inkling2_loop.attention.sliding_window_pattern", [False])[0] is not True
    ):
        raise ValueError("model dimensions or SWA metadata do not support the V reshape contract")
    derived_bytes = (2304 // 256) * 176 * 1024
    if derived_bytes != TENSORS["blk.0.attn_v.weight"]["byte_size"]:
        raise ValueError("Q5_K V row dimensions do not account for the complete payload")
    return {
        "task": "P1.337",
        "source_revision": revision,
        "source_file_sha256": source_hash,
        "model_sha256": MODEL_SHA256,
        "inventory_sha256": INVENTORY_SHA256,
        "layer0_is_sliding_window": True,
        "projection_tensor": {"name": "blk.0.attn_v.weight", **TENSORS["blk.0.attn_v.weight"]},
        "input_shape": [2304, 8],
        "input_norm_paths": {
            "initial_no_message_swa": "inputs[2] aliases inputs[0], then uses attn_norm.weight",
            "message_swa": "distinct V control input, then uses attn_norm.weight",
            "non_swa": "attn_v_inp_norm.weight (absent on layer 0)",
        },
        "projection_output_before_convolution": {"type": "F32", "shape": [1024, 8]},
        "convolution_weight": {
            "name": "blk.0.attn_v_conv.weight",
            **TENSORS["blk.0.attn_v_conv.weight"],
        },
        "swa_conv_projection": None,
        "post_convolution_transform": "reshape [128,8,8], then RMSNorm",
        "callback": {"name": "Vcur-0", "type": "F32", "shape": [128, 8, 8]},
        "q5_k_blocks_per_row": 9,
        "derived_projection_tensor_bytes": derived_bytes,
        "projection_parity_claim": False,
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
    print("PASS P1.337 pinned layer-0 V SWA source and Q5_K tensor contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
