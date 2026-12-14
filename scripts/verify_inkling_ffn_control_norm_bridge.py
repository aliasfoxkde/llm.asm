#!/usr/bin/env python3
"""Bridge later-pass control captures to the FFN normalization input graph."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
GRAPH_SLOTS = (11, 29, 41)
SHAPE = "2304,8,1,1"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def parse_graph(path: Path) -> tuple[dict[str, str], list[dict]]:
    metadata: dict[str, str] = {}
    visits: list[dict] = []
    current: dict | None = None
    with open_text(path) as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-ffn-mix-graph-audit-v1":
            raise ValueError("graph trace format mismatch")
        for line_number, line in enumerate(stream, 2):
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "visit":
                current = {"visit": int(fields[1]), "nodes": {}}
                visits.append(current)
            elif current is None:
                if len(fields) != 2:
                    raise ValueError(f"malformed graph metadata at line {line_number}")
                metadata[fields[0]] = fields[1]
            elif fields[0] == "node":
                if len(fields) != 17:
                    raise ValueError(f"malformed graph node at line {line_number}")
                node_id = int(fields[1])
                if node_id in current["nodes"]:
                    raise ValueError(f"duplicate graph node at line {line_number}")
                current["nodes"][node_id] = {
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
                raise ValueError(f"malformed graph event at line {line_number}")
    return metadata, visits


def parse_control(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    metadata: dict[str, str] = {}
    visits: dict[str, dict] = {}
    slot: str | None = None
    role: str | None = None
    with open_text(path) as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-ffn-control-capture-v1":
            raise ValueError("control trace format mismatch")
        for line_number, line in enumerate(stream, 2):
            if line.rstrip("\n") == "visit_end":
                slot, role = None, None
                continue
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed control record at line {line_number}")
            if key == "visit":
                slot, role = value, None
                if slot in visits:
                    raise ValueError(f"duplicate control slot {slot}")
                visits[slot] = {}
            elif slot is None:
                metadata[key] = value
            elif key == "role":
                role = value
                visits[slot][role] = {}
            elif key == "node_name" and role == "control_output":
                visits[slot]["control_output"]["node_name"] = value
            elif key in {"op", "type", "shape"} and role == "control_output":
                visits[slot]["control_output"][key] = value
    return metadata, visits


def validate(model: Path, graph_path: Path, control_path: Path) -> dict:
    if digest(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    graph_meta, graphs = parse_graph(graph_path)
    control_meta, controls = parse_control(control_path)
    if (
        graph_meta.get("source_revision") != SOURCE_REVISION
        or control_meta.get("source_revision") != SOURCE_REVISION
    ):
        raise ValueError("source revision mismatch")
    if graph_meta.get("prompt_token_count") != "8" or control_meta.get("prompt_token_count") != "8":
        raise ValueError("prompt token count mismatch")
    if len(graphs) != 3 or tuple(int(v["visit"]) for v in graphs) != (0, 1, 2):
        raise ValueError("expected graph visit order 0, 1, 2")
    if set(controls) != {"29", "41"}:
        raise ValueError("expected control captures at slots 29 and 41")

    results = []
    for visit, slot in zip(graphs, GRAPH_SLOTS, strict=False):
        if visit.get("norm_node") != f"norm-{slot}" or visit.get("norm_input_shape") != SHAPE:
            raise ValueError(f"FFN norm input mapping differs at slot {slot}")
        nodes = visit["nodes"]
        root_id = int(visit["root_id"])
        if root_id not in nodes or root_id != 0:
            raise ValueError(f"missing normalization input root at slot {slot}")
        root = nodes[root_id]
        if root["type"] != "f32" or root["shape"] != SHAPE:
            raise ValueError(f"normalization input type/shape differs at slot {slot}")

        if slot == 11:
            if root["op"] != "RESHAPE":
                raise ValueError("slot 11 expected the unwrapped mix output reshape")
            control_node_name = None
        else:
            if root["op"] != "ADD" or not root["name"].startswith("node_"):
                raise ValueError(f"slot {slot} expected loop control ADD as norm input")
            src = root["src"]
            if len(src) < 2 or src[0] not in nodes or src[1] not in nodes:
                raise ValueError(f"control ADD sources missing at slot {slot}")
            if nodes[src[0]]["op"] != "SUB" or nodes[src[1]]["op"] != "MUL":
                raise ValueError(f"control ADD source operations differ at slot {slot}")
            control = controls[str(slot)]["control_output"]
            if (control.get("op"), control.get("type"), control.get("shape")) != (
                "ADD",
                "f32",
                SHAPE,
            ):
                raise ValueError(f"control capture contract differs at slot {slot}")
            if control.get("node_name") != root["name"]:
                raise ValueError(f"cross-capture control node label differs at slot {slot}")
            control_node_name = root["name"]

        results.append(
            {
                "state_slot": slot,
                "norm_callback": visit["norm_node"],
                "norm_input_op": root["op"],
                "norm_input_type": root["type"],
                "norm_input_shape": root["shape"],
                "control_node_label": control_node_name,
            }
        )

    return {
        "task": "P1.224",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "evidence": "cross-capture graph-node-label and type/shape bridge; separately executed traces, no pointer identity claim",
        "slots": results,
        "normalization_arithmetic_validated": False,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--graph-trace", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.graph_trace, args.control_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS control-to-FFN-normalization graph bridge at slots 11/29/41")


if __name__ == "__main__":
    main()
