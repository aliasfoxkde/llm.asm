#!/usr/bin/env python3
"""Audit captured layer-0 attention projection joins and remaining gaps."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"
UPSTREAM = ROOT / "build/p1-165-upstream"
REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
CAPTURES = {
    "q": ("2026-12-07-p1-332-layer0-q-projection.tsv.gz", "2026-12-07-p1-332-validation.json"),
    "k": ("2026-12-07-p1-335-layer0-k-projection.tsv.gz", "2026-12-07-p1-335-validation.json"),
    "v": ("2026-12-07-p1-338-layer0-v-projection.tsv.gz", "2026-12-07-p1-338-validation.json"),
    "relative": (
        "2026-12-07-p1-341-layer0-relative-projection.tsv.gz",
        "2026-12-07-p1-341-validation.json",
    ),
}
JOIN_TENSORS = (
    "blk.0.attn_norm.weight",
    "blk.0.attn_q.weight",
    "blk.0.attn_k.weight",
    "blk.0.attn_v.weight",
    "blk.0.attn_rel.weight",
    "blk.0.attn_rel_clip.weight",
    "blk.0.attn_rel_bias.weight",
    "blk.0.attn_sink_proj.weight",
    "blk.0.attn_gate.weight",
    "blk.0.attn_output.weight",
    "blk.0.attn_post_conv.weight",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_capture_inputs() -> tuple[dict[str, np.ndarray], dict[str, str]]:
    from verify_inkling_layer0_k_projection_capture import parse as parse_k
    from verify_inkling_layer0_q_projection_capture import parse as parse_q
    from verify_inkling_layer0_q_projection_capture import read_values
    from verify_inkling_layer0_relative_projection_capture import (
        parse as parse_relative,
    )
    from verify_inkling_layer0_v_projection_capture import parse as parse_v

    captures: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    parsers = {"q": parse_q, "k": parse_k, "v": parse_v}
    for name, (filename, validation_filename) in CAPTURES.items():
        path = EVIDENCE / filename
        validation = json.loads((EVIDENCE / validation_filename).read_text())
        actual_hash = sha256(path)
        expected_hash = validation.get("capture_sha256")
        if validation.get("model_sha256") != MODEL_SHA256 or actual_hash != expected_hash:
            raise ValueError(f"{name} capture hash/model identity differs from accepted evidence")
        hashes[name] = actual_hash
        if name in parsers:
            metadata, visits = parsers[name](path)
            visit = visits.get("0")
            role = f"{name}_projection_input"
            if visit is None or role not in visit:
                raise ValueError(f"{name} capture lacks its layer-0 normalized input")
            if (
                metadata.get("source_revision") != REVISION
                or metadata.get("prompt") != "What is 1 + 1?"
                or metadata.get("prompt_token_count") != "8"
            ):
                raise ValueError(f"{name} capture metadata differs")
            captures[name] = read_values(visit[role]).reshape(-1)
        else:
            metadata, records = parse_relative(path)
            item = records.get("relative_projection_input")
            if (
                metadata.get("source_revision") != REVISION
                or metadata.get("prompt") != "What is 1 + 1?"
                or metadata.get("prompt_token_count") != "8"
                or item is None
            ):
                raise ValueError("relative projection capture metadata differs")
            captures[name] = np.fromiter(
                (float.fromhex(value) for value in item["values_hex"].split(",")),
                dtype=np.float32,
            )
        if captures[name].size != 2304 * 8 or not np.isfinite(captures[name]).all():
            raise ValueError(f"{name} normalized input dimensions/values differ")
    return captures, hashes


def audit() -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from inkling_tensor_views import InklingTensorCatalog

    commit = subprocess.run(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != REVISION:
        raise ValueError(f"pinned upstream checkout revision differs: {commit}")
    source_path = UPSTREAM / "src/models/inkling2.cpp"
    source = source_path.read_text()
    source_hash = sha256(source_path)
    lineage = json.loads((EVIDENCE / "2026-12-06-p1-331-audit.json").read_text())
    if (
        lineage.get("source_revision") != REVISION
        or lineage.get("source_file_sha256") != source_hash
        or lineage.get("model_sha256") != MODEL_SHA256
    ):
        raise ValueError("layer-0 source lineage differs from the accepted P1.331 audit")

    source_expressions = (
        "ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);",
        "ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]),",
        "ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]),",
        "ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);",
        'cb(Qcur, "Qcur", il);',
        'cb(Kcur, "Kcur", il);',
        'cb(Vcur, "Vcur", il);',
        'cb(Rcur, "Rcur", il);',
        "ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);",
        "ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);",
        "table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens));",
        "cur = build_attn(inp,",
        "Qcur, Kcur, Vcur, table, sinks, 1.0f/sqrtf(n_embd_head), il);",
        'cb(cur, "attn_out", il);',
    )
    source_positions = [source.find(expression) for expression in source_expressions]
    if any(position < 0 for position in source_positions) or source_positions != sorted(
        source_positions
    ):
        raise ValueError("pinned source attention expressions/order differ")
    tracer_path = ROOT / "scripts/reference/inkling_attention_path_audit.cpp"
    tracer = tracer_path.read_text()
    for expression in (
        '{"node_2010", "node_4598", "node_7703"}',
        "for (int visit = 0; visit < 3; ++visit)",
        "node->op == GGML_OP_FLASH_ATTN_EXT && node->src[6] == sub",
    ):
        if expression not in tracer:
            raise ValueError("existing P1.211 tracer selection contract changed")

    def manifest(filename):
        return json.loads((EVIDENCE / filename).read_text())

    catalog = InklingTensorCatalog.from_evidence(
        manifest("2026-12-04-inkling-model-manifest.json"),
        manifest("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"),
        manifest("2026-12-05-p1-132-inkling-sidecar-v1.json"),
        manifest("2026-12-05-p1-122-inkling-tensor-role-map.json"),
    )
    tensors = {}
    for name in JOIN_TENSORS:
        view = catalog.get(name)
        tensors[name] = {
            "type_id": view.ggml_type_id,
            "type_name": view.ggml_type_name,
            "shape": list(view.shape),
            "bytes": view.byte_size,
        }

    inputs, capture_hashes = read_capture_inputs()
    reference = inputs["q"]
    exact_bridges = {
        name: bool(np.array_equal(reference, values))
        for name, values in inputs.items()
        if name != "q"
    }
    if not all(exact_bridges.values()):
        raise AssertionError(
            "layer-0 Q/K/V/relative captures do not share the same normalized input"
        )

    return {
        "task": "P1.364",
        "source_revision": REVISION,
        "source_file_sha256": source_hash,
        "existing_attention_tracer_sha256": sha256(tracer_path),
        "existing_tracer_scope": "P1.211 hard-codes three layer-11 relative-table producers; it does not select physical layer 0",
        "model_sha256": MODEL_SHA256,
        "source_attention_order_verified": True,
        "source_expression_count": len(source_expressions),
        "capture_sha256": capture_hashes,
        "normalization": {
            "input_values": int(reference.size),
            "q_k_v_relative_inputs_bitwise_equal": True,
            "target_normalization_tensor": "blk.0.attn_norm.weight",
        },
        "layer0_tensor_contracts": tensors,
        "existing_capture_gap": [
            "same-run attn_sink_proj output and zero-sink tensor",
            "padded relative-bias table matmul output",
            "table-minus-sink SUB output",
            "layer-0 FLASH_ATTN_EXT Q/K/V, mask, indices, sink, bias and output binding",
            "attention gate and attn_out callback composed from the same run",
        ],
        "next_capture": "one CPU run selecting layer-0 visit 0 and capturing sink/table/SUB/fused-attention inputs and outputs alongside Q/K/V/Rcur",
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.364 layer-0 Q/K/V/R input bridge and source-order audit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
