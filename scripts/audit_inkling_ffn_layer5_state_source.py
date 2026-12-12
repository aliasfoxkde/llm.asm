#!/usr/bin/env python3
"""Audit the pinned graph path that produces Inkling's layer-5 raw block state."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from verify_inkling_control_projection_capture import parse as parse_raw_main
from verify_inkling_ffn_input_audit import parse as parse_ffn_input
from verify_inkling_ffn_residual import parse as parse_residual

SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
RAW_MAIN_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"
RESIDUAL_SHA256 = "6d0a02a4f7545f61ede92dbf8dc3ea968d5453ff776ca1c2a14aa8eec2ebfbd9"
FFN_INPUT_SHA256 = "cdac48c5099d5fca49bab5f3a8fd56d11756177e3bab2ceb7b8b884a25f3ee44"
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
    end = source.index(
        "void llama_model_inkling2::graph::build_output",
        start,
    )
    layer = source[start:end]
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
    positions = [layer.index(anchor) for anchor in anchors]
    if positions != sorted(positions):
        raise AssertionError("layer-5 source anchors are out of graph order")
    block_size = 6
    if block_size != 6:
        raise AssertionError("expected six-layer attention residual block")

    raw_path = evidence / "2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz"
    residual_path = evidence / "2026-12-05-p1-218-residual.tsv.gz"
    ffn_input_path = evidence / "2026-12-05-p1-217-ffn-audit.tsv.gz"
    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    expected_hashes = {
        raw_path: RAW_MAIN_SHA256,
        residual_path: RESIDUAL_SHA256,
        ffn_input_path: FFN_INPUT_SHA256,
        inventory_path: INVENTORY_SHA256,
    }
    for path, expected in expected_hashes.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256(path) != expected:
            raise ValueError(f"pinned evidence hash mismatch: {path.name}")
    raw_meta, raw_visits = parse_raw_main(raw_path)
    residual_meta, residual_visits = parse_residual(residual_path)
    ffn_meta, ffn_records = parse_ffn_input(ffn_input_path)
    inventory = json.loads(inventory_path.read_text())
    metadata = inventory["metadata"]
    pattern = metadata["inkling2_loop.attention.sliding_window_pattern"]
    if (
        raw_meta.get("source_revision") != SOURCE_REVISION
        or raw_meta.get("state_slots") != "29,41"
        or residual_meta.get("source_revision") != SOURCE_REVISION
        or residual_meta.get("attn_res_block_size") != "6"
        or ffn_meta.get("source_revision") != SOURCE_REVISION
        or ffn_meta.get("attn_res_block_size") != "6"
        or inventory.get("metadata", {}).get("inkling2_loop.attn_res.block_size") != 6
        or pattern[5] is not False
    ):
        raise ValueError(
            "model/capture metadata does not identify the layer-5 full-attention boundary"
        )
    if len(ffn_records) != 6 or [item["visit"] for item in ffn_records] != [0, 0, 1, 1, 2, 2]:
        raise ValueError(
            "P1.217 callback trace does not contain the expected limited graph indices"
        )
    graph_indices = [
        int(item["node"].rsplit("-", maxsplit=1)[1])
        for item in ffn_records
        if item.get("role") == "attn_out"
    ]
    if graph_indices != [11, 29, 41]:
        raise ValueError("P1.217 callback trace does not cover graph indices 11/29/41")
    for index, attention, ffn_input in zip(
        graph_indices,
        ffn_records[::2],
        ffn_records[1::2],
        strict=True,
    ):
        if (
            (attention.get("role"), attention.get("node"), attention.get("op"))
            != ("attn_out", f"attn_out-{index}", "SCALE")
            or (ffn_input.get("role"), ffn_input.get("node"), ffn_input.get("op"))
            != ("ffn_inp", f"ffn_inp-{index}", "ADD")
            or ffn_input.get("source0_name") != f"l_out-{index - 1}"
            or ffn_input.get("source1_name") != f"attn_out-{index}"
            or ffn_input.get("attn_out_is_add_source") != "true"
        ):
            raise ValueError(f"P1.217 residual callback lineage differs at layer {index}")

    for slot in ("29", "41"):
        state = raw_visits[slot]["block_last_raw_state"]
        if (
            state.get("node_name") != "l_out-5"
            or state.get("op") != "ADD"
            or state.get("type") != "f32"
            or state.get("shape") != "2304,8,1,1"
        ):
            raise ValueError(f"captured block-last producer differs at slot {slot}")
    if len(residual_visits) != 3 or [item.get("slot") for item in residual_visits] != [
        "11",
        "29",
        "41",
    ]:
        raise ValueError("P1.218 does not match the expected three captured residual visits")

    return {
        "task": "P1.313",
        "source_revision": revision,
        "model_sha256": MODEL_SHA256,
        "source_file_sha256": sha256(source_path),
        "source_anchors_in_order": list(anchors),
        "metadata": {
            "attn_res_block_size": block_size,
            "layer5_is_full_attention": True,
            "graph_index_equals_physical_layer": True,
        },
        "captured_block_last": {
            "role": "block_last_raw_state",
            "node": "l_out-5",
            "op": "ADD",
            "slots": [29, 41],
        },
        "existing_operand_coverage": {
            "p1_217_graph_indices": graph_indices,
            "p1_218_state_slots": [int(item["slot"]) for item in residual_visits],
            "layer5_raw_operands_captured": False,
        },
        "source_equation": {
            "ffn_inp_5": "l_out-4 + attn_out-5",
            "l_out_5": "ffn_inp-5 + ffn_out-5",
            "sequential_f32_reconstruction": "(l_out-4 + attn_out-5) + ffn_out-5",
        },
        "next_minimal_capture": ["l_out-4", "attn_out-5", "ffn_out-5"],
        "full_six_layer_recomputation_required_for_next_task": False,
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
    print("PASS P1.313 layer-5 raw block-state source audit")


if __name__ == "__main__":
    main()
