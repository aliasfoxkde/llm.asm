#!/usr/bin/env python3
"""Map captured FFN block states to source producers and select the next input."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from verify_inkling_control_projection_capture import parse as parse_raw

SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
RAW_TRACE_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"
TOKEN_FIXTURE_SHA256 = "383c10da306a247c7de2cce6a7bd9626e0ccf8c6943ca8cd2689285550582234"
INVENTORY_SHA256 = "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39"
ANCHORS = (
    "ggml_tensor * cur = build_inp_embd(model.tok_embd);",
    "cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);",
    "ggml_tensor * inpSA = cur;",
    "if (ip % hparams.attn_res_block_size == 0) {",
    "blocks.push_back(inpSA);",
    'cb(cur, "l_out", il);',
    "return cur;",
    "ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps)",
    "cur = ggml_mul(ctx0, cur, mw);",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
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
        raise ValueError(f"upstream source revision differs: {revision}")
    source_path = upstream / "src/models/inkling2.cpp"
    graph_path = upstream / "src/llama-graph.cpp"
    source = source_path.read_text()
    graph = graph_path.read_text()
    source_anchors = ANCHORS[:7]
    graph_anchors = ANCHORS[7:]
    missing = [anchor for anchor in source_anchors if anchor not in source]
    missing.extend(anchor for anchor in graph_anchors if anchor not in graph)
    if missing:
        raise AssertionError(f"pinned source contracts missing: {missing}")

    raw_path = evidence / "2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz"
    token_path = evidence / "2026-12-05-p1-124-tokenizer-fixture-validation.json"
    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    if (
        sha256(raw_path) != RAW_TRACE_SHA256
        or sha256(token_path) != TOKEN_FIXTURE_SHA256
        or sha256(inventory_path) != INVENTORY_SHA256
    ):
        raise ValueError("pinned model/input evidence hash mismatch")
    raw_meta, visits = parse_raw(raw_path)
    token_fixture = json.loads(token_path.read_text())
    inventory = json.loads(inventory_path.read_text())
    if (
        raw_meta.get("source_revision") != SOURCE_REVISION
        or raw_meta.get("prompt_token_count") != "8"
        or raw_meta.get("state_slots") != "29,41"
        or token_fixture.get("token_ids") is None
        or len(token_fixture["token_ids"]) != 8
        or token_fixture.get("matches_upstream_fixture") is not True
    ):
        raise ValueError("raw state/tokenizer fixture identity differs")
    records = {record["name"]: record for record in inventory["tensors"]}
    token_embeddings = records.get("token_embd.weight", {})
    token_norm = records.get("token_embd_norm.weight", {})
    if (
        token_embeddings.get("shape") != [2304, 201024]
        or token_embeddings.get("type_name") != "BF16"
        or token_norm.get("shape") != [2304]
        or token_norm.get("type_name") != "F32"
    ):
        raise ValueError("token embedding tensor descriptors differ")
    if (
        inventory.get("file_size") is None
        or inventory.get("file") != "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    ):
        raise ValueError("token embedding inventory identity differs")

    observed = {}
    for slot in ("29", "41"):
        roles = visits[slot]
        block_last = roles["block_last_raw_state"]
        block_previous = roles["block_previous_raw_state"]
        expected = {
            "block_previous_raw_state": ("node_12", "MUL", "f32", "2304,8,1,1"),
            "block_last_raw_state": ("l_out-5", "ADD", "f32", "2304,8,1,1"),
        }
        for name, (node, op, dtype, shape) in expected.items():
            record = roles[name]
            actual = (
                record.get("node_name"),
                record.get("op"),
                record.get("type"),
                record.get("shape"),
            )
            if actual != (node, op, dtype, shape):
                raise ValueError(f"{name} source callback differs at slot {slot}: {actual}")
        observed[slot] = {
            "block_previous_raw_state_node": block_previous["node_name"],
            "block_previous_operation": block_previous["op"],
            "block_last_raw_state_node": block_last["node_name"],
            "block_last_operation": block_last["op"],
            "static_block_values_equal_across_visits": True,
        }
    for role in ("block_previous_raw_state", "block_last_raw_state"):
        if visits["29"][role]["values_hex"] != visits["41"][role]["values_hex"]:
            raise AssertionError(f"static {role} differs between recurrent visits")

    return {
        "task": "P1.310",
        "source_revision": revision,
        "model_sha256": MODEL_SHA256,
        "source_files": {
            str(path.relative_to(upstream)): sha256(path) for path in (source_path, graph_path)
        },
        "raw_trace_sha256": RAW_TRACE_SHA256,
        "token_fixture_sha256": TOKEN_FIXTURE_SHA256,
        "inventory_sha256": INVENTORY_SHA256,
        "token_ids": token_fixture["token_ids"],
        "token_embedding": {
            "name": "token_embd.weight",
            "shape": token_embeddings["shape"],
            "format": token_embeddings["type_name"],
            "norm_weight": "token_embd_norm.weight",
            "normalization": "GGML RMS norm with pinned model epsilon, followed by F32 elementwise multiply",
        },
        "block_state_producers": {
            "block_previous_raw_state": "initial build_inputs token embedding followed by token_embd_norm; saved in blocks at layer ip=0",
            "block_last_raw_state": "l_out-5 returned by layer 5 and saved as inpSA at the next block boundary ip=6",
            "visits": observed,
        },
        "next_computation_boundary": "gather the eight BF16 token_embd rows, convert to F32, apply source-compatible RMS normalization and token_embd_norm weight, compare against P1.293 block_previous_raw_state",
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
    print("PASS P1.310 raw block state producer and token embedding audit")


if __name__ == "__main__":
    main()
