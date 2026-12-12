#!/usr/bin/env python3
"""Pin the layer-0 relative-position projection and Rcur callback contract."""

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
    "blk.0.attn_rel.weight": {
        "shape": [2304, 384],
        "type_id": 30,
        "type_name": "BF16",
        "offset": 1273096320,
        "byte_size": 1769472,
    },
    "blk.0.attn_rel_clip.weight": {
        "shape": [16, 24],
        "type_id": 0,
        "type_name": "F32",
        "offset": 1274931328,
        "byte_size": 1536,
    },
    "blk.0.attn_rel_bias.weight": {
        "shape": [16, 1024],
        "type_id": 0,
        "type_name": "F32",
        "offset": 1274865792,
        "byte_size": 65536,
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
        "inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);",
        "ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);",
        "Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);",
        "Rcur = ggml_mul(ctx0, Rcur, tau);",
        'cb(Rcur, "Rcur", il);',
    )
    # Tau multiplication is conditional on !is_swa; source-order it after clip.
    positions = [layer.index(anchor) for anchor in anchors]
    if positions != sorted(positions):
        raise AssertionError("relative projection/reshape/clip/tau/callback source order differs")
    if (
        "if (!is_swa) {\n            Qcur = ggml_mul(ctx0, Qcur, tau);\n            Rcur = ggml_mul(ctx0, Rcur, tau);\n        }"
        not in layer
    ):
        raise AssertionError("relative tau scaling is no longer restricted to non-SWA layers")

    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    if sha256(inventory_path) != INVENTORY_SHA256:
        raise ValueError("pinned tensor inventory hash differs")
    inventory = json.loads(inventory_path.read_text())
    tensors = {item["name"]: item for item in inventory["tensors"]}
    for name, expected in TENSORS.items():
        actual = tensors.get(name)
        if actual is None or any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"relative-position tensor contract differs: {name}")
    metadata = inventory["metadata"]
    relative_length = metadata.get("inkling2_loop.attention.relative_length")
    head_count = metadata.get("inkling2_loop.attention.head_count")
    if (
        relative_length != 16
        or not head_count
        or set(head_count) != {24}
        or metadata.get("inkling2_loop.attention.relative_clip") != 8.0
        or metadata.get("inkling2_loop.attention.sliding_window_pattern", [False])[0] is not True
    ):
        raise ValueError("relative length, head count, clipping or SWA metadata differs")
    output_width = relative_length * head_count[0]
    if output_width != 384:
        raise ValueError(
            "relative projection width does not match relative length times head count"
        )
    return {
        "task": "P1.340",
        "source_revision": revision,
        "source_file_sha256": source_hash,
        "model_sha256": MODEL_SHA256,
        "inventory_sha256": INVENTORY_SHA256,
        "layer0_is_sliding_window": True,
        "input": {"type": "F32", "shape": [2304, 8], "producer": "shared SWA attn_norm input[0]"},
        "projection_tensor": {"name": "blk.0.attn_rel.weight", **TENSORS["blk.0.attn_rel.weight"]},
        "projection_output_before_reshape": {"type": "F32", "shape": [384, 8]},
        "reshape": {
            "shape": [16, 24, 8],
            "relative_length": relative_length,
            "heads": head_count[0],
        },
        "clip_tensor": {
            "name": "blk.0.attn_rel_clip.weight",
            **TENSORS["blk.0.attn_rel_clip.weight"],
        },
        "relative_clip": metadata["inkling2_loop.attention.relative_clip"],
        "tau_scaling": "skipped for SWA layer 0; applied only under !is_swa",
        "callback": {"name": "Rcur-0", "type": "F32", "shape": [16, 24, 8]},
        "relative_bias_tensor": {
            "name": "blk.0.attn_rel_bias.weight",
            **TENSORS["blk.0.attn_rel_bias.weight"],
        },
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
    print("PASS P1.340 pinned layer-0 relative-position projection contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
