#!/usr/bin/env python3
"""Validate the pinned one-thread layer-0 attention join capture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
EXPECTED_SHAPES = {
    "relative_table": ("MUL_MAT", "f32", "1025,24,8,1"),
    "padded_relative_bias": ("PAD", "f32", "16,1025,1,1"),
    "relative_bias_weight": ("NONE", "f32", "16,1024,1,1"),
    "relative_context": ("SCALE", "f32", "16,24,8,1"),
    "table_sink_sub": ("SUB", "f32", "1025,24,8,1"),
    "sink_projection": ("MUL_MAT", "f32", "24,8,1,1"),
    "learned_sink": ("RESHAPE", "f32", "1,24,8,1"),
    "fused_attention": ("FLASH_ATTN_EXT", "f32", "128,24,8,1"),
    "gated_attention": ("MUL", "f32", "3072,8,1,1"),
    "query": ("PERMUTE", "f32", "128,8,24,1"),
    "key": ("PERMUTE", "f16", "128,256,8,1"),
    "value": ("PERMUTE", "f16", "128,256,8,1"),
    "mask": ("NONE", "f16", "256,8,1,1"),
    "zero_sink": ("FILL", "f32", "24,1,1,1"),
    "zero_sink_operand": ("FILL", "f32", "24,1,1,1"),
    "relative_bias": ("SUB", "f32", "1025,24,8,1"),
    "relative_indices": ("NONE", "i32", "256,8,1,1"),
    "attention_gate": ("UNARY", "f32", "3072,8,1,1"),
    "attention_gate_projection": ("MUL_MAT", "f32", "3072,8,1,1"),
    "attention_projection": ("MUL_MAT", "f32", "2304,8,1,1"),
    "attention_output": ("SSM_CONV", "f32", "2304,8,1,1"),
}
EXPECTED_FINITE = {
    "Qcur-0": 24576,
    "Kcur-0": 8192,
    "Vcur-0": 8192,
    "Rcur-0": 3072,
    "node_65": 196800,
    "node_66": 192,
    "node_68": 196800,
    "node_69": 24576,
    "node_74": 24576,
    "node_72": 24576,
    "node_73": 24576,
    "node_75": 18432,
    "node_84": 18432,
    "node_58": 24,
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def parse(
    path: Path,
) -> tuple[dict[str, str], dict[str, dict[str, object]], list[dict[str, object]]]:
    metadata: dict[str, str] = {}
    nodes: dict[str, dict[str, object]] = {}
    observed: list[dict[str, object]] = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split("\t")
        if fields[0] == "format":
            if fields != ["format", "inkling-layer0-attention-capture-v1"]:
                raise ValueError("capture format differs")
        elif fields[0] == "node" and len(fields) == 16:
            if fields[1] in nodes:
                raise ValueError(f"duplicate node role {fields[1]}")
            nodes[fields[1]] = {
                "op": fields[2],
                "name": fields[3],
                "type": fields[4],
                "shape": fields[5],
                "sources": fields[6:],
            }
        elif fields[0] == "observed" and len(fields) == 7:
            observed.append(
                {
                    "op": fields[1],
                    "name": fields[2],
                    "type": fields[3],
                    "shape": fields[4],
                    "finite": int(fields[5]),
                    "max_abs": float(fields[6]),
                }
            )
        elif len(fields) == 2 and fields[0] not in metadata:
            metadata[fields[0]] = fields[1]
        else:
            raise ValueError(f"malformed or duplicate trace field at line {number}")
    return metadata, nodes, observed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    identity = parser.add_mutually_exclusive_group(required=True)
    identity.add_argument("--model", type=Path)
    identity.add_argument("--model-sha256")
    source_identity = parser.add_mutually_exclusive_group(required=True)
    source_identity.add_argument("--source-file", type=Path)
    source_identity.add_argument("--source-sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metadata, nodes, observed = parse(args.trace)
    model_hash = digest(args.model) if args.model else args.model_sha256
    source_hash = digest(args.source_file) if args.source_file else args.source_sha256
    if model_hash != MODEL_SHA256:
        raise ValueError("model SHA256 differs from the pinned IQ3_S artifact")
    if source_hash != SOURCE_FILE_SHA256:
        raise ValueError("pinned Inkling source file SHA256 differs")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
    ):
        raise ValueError("pinned source or fixed prompt metadata differs")
    if metadata.get("thread_count") != "1" or metadata.get("flash_callback_observations") != "48":
        raise ValueError("one-thread execution or full decode callback coverage differs")
    if set(nodes) != set(EXPECTED_SHAPES):
        raise ValueError(f"node role coverage differs: {sorted(nodes)}")
    for role, expected in EXPECTED_SHAPES.items():
        node = nodes[role]
        actual = (node["op"], node["type"], node["shape"])
        if actual != expected:
            raise ValueError(f"{role} contract differs: {actual} != {expected}")
    if nodes["zero_sink"]["name"] != nodes["zero_sink_operand"]["name"]:
        raise ValueError("captured zero sink differs from the fused attention binding")
    expected_bindings = {
        "relative_bias_weight": (),
        "padded_relative_bias": (nodes["relative_bias_weight"]["name"],),
        "sink_projection": ("blk.0.attn_sink_proj.weight",),
        "table_sink_sub": (nodes["relative_table"]["name"],),
        "fused_attention": (
            nodes["query"]["name"],
            nodes["key"]["name"],
            nodes["value"]["name"],
            nodes["mask"]["name"],
            nodes["zero_sink"]["name"],
            nodes["relative_bias"]["name"],
            nodes["relative_indices"]["name"],
        ),
        "attention_output": ("blk.0.attn_post_conv.weight",),
        "attention_gate_projection": ("blk.0.attn_gate.weight",),
        "attention_projection": ("blk.0.attn_output.weight",),
        "attention_gate": (nodes["attention_gate_projection"]["name"],),
        "gated_attention": (),
    }
    for role, sources in expected_bindings.items():
        actual_sources = nodes[role]["sources"]
        selected: tuple[Any, ...]
        if role == "fused_attention":
            selected = (
                actual_sources[0],  # type: ignore[index]
                actual_sources[1],  # type: ignore[index]
                actual_sources[2],  # type: ignore[index]
                actual_sources[3],  # type: ignore[index]
                actual_sources[4],  # type: ignore[index]
                actual_sources[6],  # type: ignore[index]
                actual_sources[7],  # type: ignore[index]
            )
        elif role == "table_sink_sub":
            selected = (actual_sources[0],)  # type: ignore[index]
        elif role == "relative_bias_weight":
            selected = ()
            if nodes[role]["name"] != "blk.0.attn_rel_bias.weight":
                raise ValueError("relative-bias GGUF weight identity differs")
        elif role == "gated_attention":
            if nodes[role]["sources"][1] != nodes["attention_gate"]["name"]:  # type: ignore[index]
                raise ValueError("gate multiplication does not consume the captured gate")
            selected = ()
        else:
            selected = (
                actual_sources[0]  # type: ignore[index]
                if role
                in {
                    "padded_relative_bias",
                    "sink_projection",
                    "attention_gate",
                    "attention_gate_projection",
                    "attention_projection",
                }
                else actual_sources[1],  # type: ignore[index]
            )
        if selected != sources:
            raise ValueError(f"{role} source binding differs: {selected} != {sources}")
    if nodes["relative_table"]["sources"][1] != nodes["relative_context"]["name"]:  # type: ignore[index]
        raise ValueError("relative-table matmul does not consume the captured Rcur node")
    finite_by_name = {row["name"]: row for row in observed}
    for name, count in EXPECTED_FINITE.items():
        row = finite_by_name.get(name)
        if not row or row["finite"] != count or not row["max_abs"] >= 0:  # type: ignore[operator]
            raise ValueError(f"finite-value coverage missing or invalid for {name}")
    if finite_by_name["node_58"]["max_abs"] != 0.0:
        raise ValueError("the model-backed zero sink contains a nonzero value")
    evidence = {
        "task": "P1.365",
        "result": "PASS pinned layer-0 attention callback join capture",
        "source_revision": SOURCE_REVISION,
        "source_file_sha256": source_hash,
        "model_sha256": model_hash,
        "trace_sha256": digest(args.trace),
        "prompt_token_count": 8,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "cpu_threads": 1,
        "flash_callback_observations": 48,
        "node_roles": sorted(nodes),
        "finite_output_counts": EXPECTED_FINITE,
        "max_abs_by_node": {name: finite_by_name[name]["max_abs"] for name in EXPECTED_FINITE},
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.write_text(json.dumps(evidence, indent=2) + "\n")
    print(
        f"PASS P1.365 pinned layer-0 attention capture: {len(nodes)} graph roles, "
        "48 flash callbacks, finite outputs"
    )


if __name__ == "__main__":
    main()
