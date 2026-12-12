#!/usr/bin/env python3
"""Audit pinned source and capture lineage for Inkling's layer-1 state."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from verify_inkling_control_projection_capture import parse

SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
LAYER2_CAPTURE_SHA256 = "040ec9f4c59227a9012562c88fbaf5ed55f566b4af2fef26ead5f2d58734ec32"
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
    start = source.index("ggml_tensor * llama_model_inkling2::graph::build_layer")
    end = source.index("void llama_model_inkling2::graph::build_output", start)
    layer_source = source[start:end]
    anchors = (
        "ggml_tensor * inpSA = cur;",
        'cb(cur, "attn_out", il);',
        "if (ip % hparams.attn_res_block_size == 0) {",
        "cur = ggml_add(ctx0, inpSA, cur);",
        "ggml_tensor * ffn_inp = cur;",
        'cb(ffn_inp, "ffn_inp", il);',
        'cb(cur, "ffn_out", il);',
        "cur = ggml_add(ctx0, ffn_inp, cur);",
        'cb(cur, "l_out", il);',
        "return cur;",
    )
    positions = [layer_source.index(anchor) for anchor in anchors]
    if positions != sorted(positions):
        raise AssertionError("layer residual source anchors are out of graph order")

    capture_path = evidence / "2026-12-06-p1-323-layer2-operands.tsv.gz"
    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    for path, expected in (
        (capture_path, LAYER2_CAPTURE_SHA256),
        (inventory_path, INVENTORY_SHA256),
    ):
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"pinned evidence missing or hash differs: {path.name}")

    capture_meta, visits = parse(capture_path)
    metadata = json.loads(inventory_path.read_text())["metadata"]
    pattern = metadata["inkling2_loop.attention.sliding_window_pattern"]
    block_size = metadata.get("inkling2_loop.attn_res.block_size")
    if (
        capture_meta.get("format") != "inkling-ffn-layer2-raw-operands-v1"
        or capture_meta.get("source_revision") != SOURCE_REVISION
        or capture_meta.get("state_slots") != "29,41"
        or block_size != 6
        or pattern[1] is not True
        or 1 % block_size == 0
        or set(visits) != {"29", "41"}
    ):
        raise ValueError("layer-1 source/capture metadata differs")

    records = [visits[slot].get("prior_l_out", {}) for slot in ("29", "41")]
    for record in records:
        if (
            record.get("node_name") != "l_out-1"
            or record.get("op") != "ADD"
            or record.get("type") != "f32"
            or record.get("shape") != "2304,8,1,1"
            or record.get("source0_name") != "ffn_inp-1"
            or record.get("source1_name") != "ffn_out-1"
        ):
            raise ValueError("captured l_out-1 producer contract differs")
    if records[0]["values_hex"] != records[1]["values_hex"]:
        raise ValueError("l_out-1 differs between recurrent validation slots")

    return {
        "task": "P1.325",
        "source_revision": revision,
        "source_file_sha256": sha256(source_path),
        "model_sha256": MODEL_SHA256,
        "capture_sha256": LAYER2_CAPTURE_SHA256,
        "layer_index": 1,
        "attention_is_sliding_window": True,
        "attn_res_block_size": block_size,
        "captured_l_out_1": {
            "node": "l_out-1",
            "op": "ADD",
            "source0": "ffn_inp-1",
            "source1": "ffn_out-1",
            "slots": [29, 41],
            "bitwise_static_across_slots": True,
        },
        "source_equation": {
            "ffn_inp_1": "l_out-0 + attn_out-1",
            "l_out_1": "ffn_inp-1 + ffn_out-1",
            "sequential_f32_reconstruction": "(l_out-0 + attn_out-1) + ffn_out-1",
        },
        "next_minimal_capture": ["l_out-0", "attn_out-1", "ffn_out-1"],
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
    print("PASS P1.325 layer-1 raw block-state source audit")


if __name__ == "__main__":
    main()
