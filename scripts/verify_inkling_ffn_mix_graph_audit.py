#!/usr/bin/env python3
"""Verify the captured internal graph structure of Inkling's FFN cross-layer mix."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
GRAPH_INDEXES = (11, 29, 41)
QUERY_TENSORS = (
    "blk.11.ffn_res_query.weight",
    "blk.11.ffn_res_query.weight",
    "blk.11.ffn_res_query.weight",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_trace(path: Path) -> tuple[dict[str, str], list[dict]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: list[dict] = []
    current: dict | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-ffn-mix-graph-audit-v1":
            raise ValueError("trace format mismatch")
        for line_number, line in enumerate(stream, 2):
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "visit":
                current = {"visit": int(fields[1]), "nodes": {}}
                visits.append(current)
            elif current is None:
                if len(fields) != 2:
                    raise ValueError(f"malformed metadata at line {line_number}")
                metadata[fields[0]] = fields[1]
            elif fields[0] == "node":
                if len(fields) != 7 + 10:
                    raise ValueError(f"malformed node at line {line_number}: {len(fields)} columns")
                node_id = int(fields[1])
                if node_id in current["nodes"]:
                    raise ValueError(f"duplicate node {node_id} at visit {current['visit']}")
                current["nodes"][node_id] = {
                    "id": node_id,
                    "op": fields[2],
                    "type": fields[3],
                    "shape": fields[4],
                    "name": fields[5],
                    "role": fields[6],
                    "src": [int(value) for value in fields[7:]],
                }
            elif len(fields) == 2:
                current[fields[0]] = fields[1]
            else:
                raise ValueError(f"malformed event at line {line_number}")
    return metadata, visits


def require_node(nodes: dict[int, dict], node_id: int, op: str | None = None) -> dict:
    if node_id < 0 or node_id not in nodes:
        raise ValueError(f"missing source node {node_id}")
    node = nodes[node_id]
    if op is not None and node["op"] != op:
        raise ValueError(f"node {node_id} expected {op}, got {node['op']}")
    return node


def validate(model: Path, trace: Path) -> dict:
    if sha256_file(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse_trace(trace)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("pinned source or prompt mismatch")
    if len(visits) != len(GRAPH_INDEXES):
        raise ValueError("expected exactly three graph visits")

    results = []
    for visit_number, (visit, graph_index, query_name) in enumerate(
        zip(visits, GRAPH_INDEXES, QUERY_TENSORS, strict=False)
    ):
        if visit["visit"] != visit_number:
            raise ValueError("visit order mismatch")
        nodes = visit["nodes"]
        count = int(visit["node_count"])
        if len(nodes) != count or set(nodes) != set(range(count)):
            raise ValueError(f"incomplete node ancestry at visit {graph_index}")
        for node in nodes.values():
            for source_id in node["src"]:
                if source_id != -1 and source_id not in nodes:
                    raise ValueError(f"dangling source edge at visit {graph_index}")

        root = require_node(nodes, int(visit["root_id"]))
        if root["id"] != 0 or root["type"] != "f32" or root["shape"] != "2304,8,1,1":
            raise ValueError(f"post-mix root contract differs at visit {graph_index}")
        if (
            visit.get("norm_node") != f"norm-{graph_index}"
            or visit.get("norm_input_shape") != root["shape"]
        ):
            raise ValueError(f"norm callback binding differs at visit {graph_index}")

        # The loop body applies a control message to the mix output on later passes.
        if graph_index == 11:
            mixed = (
                require_node(nodes, root["src"][0], "MUL_MAT") if root["op"] == "RESHAPE" else None
            )
            if mixed is None:
                raise ValueError("first core visit should reshape the direct mix output")
            control_wrapped = False
        else:
            control_sum = (
                require_node(nodes, root["src"][0], "SUB") if root["op"] == "ADD" else None
            )
            if control_sum is None or require_node(nodes, control_sum["src"][0], "RESHAPE") is None:
                raise ValueError(f"loop control wrapper differs at visit {graph_index}")
            mixed = require_node(nodes, nodes[control_sum["src"][0]]["src"][0], "MUL_MAT")
            control_wrapped = True

        probabilities = require_node(nodes, mixed["src"][0], "SOFT_MAX")
        score_matmul = require_node(nodes, probabilities["src"][0], "MUL_MAT")
        state_stack = require_node(nodes, score_matmul["src"][0], "CONCAT")
        query_repeat = require_node(nodes, score_matmul["src"][1], "REPEAT")
        query_node = require_node(nodes, query_repeat["src"][0])
        if (
            query_node["name"] != query_name
            or query_node["op"] != "NONE"
            or query_node["shape"] != "2304,1,1,1"
        ):
            raise ValueError(f"learned FFN query contract differs at visit {graph_index}")
        if probabilities["shape"] != "3,1,8,1" or state_stack["shape"] != "2304,3,8,1":
            raise ValueError(f"score/stack tensor shapes differ at visit {graph_index}")
        if query_repeat["shape"] != "2304,1,8,1":
            raise ValueError(f"query repeat shape differs at visit {graph_index}")
        final_states = require_node(nodes, mixed["src"][1], "CONT")
        if final_states["shape"] != "3,2304,8,1":
            raise ValueError(f"weighted state shape differs at visit {graph_index}")
        if not any(node["role"] == "ffn_inp" for node in nodes.values()):
            raise ValueError(
                f"current FFN input missing from state ancestry at visit {graph_index}"
            )

        results.append(
            {
                "visit_index": visit_number,
                "graph_index": graph_index,
                "state_slot": graph_index,
                "ancestry_nodes": count,
                "mix_operator_chain": ["score MUL_MAT", "SOFT_MAX", "weighted-state MUL_MAT"],
                "normalized_state_stack_shape": state_stack["shape"],
                "query_tensor": query_name,
                "query_shape": query_node["shape"],
                "post_mix_control_wrapper_present": control_wrapped,
                "current_ffn_inp_in_state_ancestry": True,
            }
        )
    return {
        "task": "P1.220",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "pinned upstream graph ancestry captured from the unique post-mix norm input",
        "visits": results,
        "mix_arithmetic_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS FFN cross-layer mix ancestry at slots 11/29/41; math not evaluated")


if __name__ == "__main__":
    main()
