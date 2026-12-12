#!/usr/bin/env python3
"""Audit pinned IQ4_NL MUL_MAT_ID route captures without claiming dot parity."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from inkling_tensor_views import VerifiedTensorPayloads
from test_q5_k_q8_k_matvec import MODEL_SHA256, load_catalog

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "inkling-iq4-nl-projection-traces-v1"
PROMPT = "What is 1 + 1?"
IQ4_NL_TYPE = 20


def parse_trace(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    lines = path.read_text().splitlines()
    if not lines or lines[0] != f"format\t{FORMAT}":
        raise ValueError("unsupported IQ4_NL indexed projection trace format")
    header: dict[str, str] = {}
    records: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in lines[1:]:
        key, separator, value = line.partition("\t")
        if not separator:
            raise ValueError("malformed trace field")
        if key == "record_start":
            if current is not None or value != str(len(records)):
                raise ValueError("duplicate, nested, or out-of-order record")
            current = {}
            continue
        target = header if current is None else current
        if key in target:
            raise ValueError(f"duplicate trace field: {key}")
        target[key] = value
        if key == "projection_hex":
            if current is None:
                raise ValueError("projection data outside record")
            records.append(current)
            current = None
    if current is not None:
        raise ValueError("unterminated projection record")
    if set(header) != {"prompt", "prompt_token_count", "last_prompt_token_id", "capture_count"}:
        raise ValueError("trace header differs from contract")
    if int(header["capture_count"]) != len(records):
        raise ValueError("capture count differs from records")
    required = {
        "weight_name",
        "weight_ggml_type_id",
        "input_width",
        "output_width",
        "expert_count",
        "selection_count",
        "source_token_slots",
        "captured_token_slot",
        "expert_ids",
        "activation_hex",
        "projection_hex",
    }
    if any(set(record) != required for record in records):
        raise ValueError("indexed projection record differs from schema")
    return header, records


def expected_occurrences(name: str) -> int:
    try:
        layer = int(name.split(".", 2)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"unexpected IQ4_NL tensor name: {name}") from exc
    return 3 if 6 <= layer < 18 else 1


def verify_trace(trace_path: Path, model_path: Path) -> dict:
    trace_bytes = trace_path.read_bytes()
    header, records = parse_trace(trace_path)
    if header["prompt"] != PROMPT:
        raise ValueError("trace prompt differs from fixed prompt")
    catalog = load_catalog()
    expected_names = {t.name for t in catalog if t.ggml_type_id == IQ4_NL_TYPE and t.rank == 3}
    counts = Counter(r["weight_name"] for r in records)
    if len(records) != 45 or len(expected_names) != 21 or set(counts) != expected_names:
        raise ValueError("IQ4_NL expert-matrix graph coverage differs from pinned inventory")
    for name in expected_names:
        if counts[name] != expected_occurrences(name):
            raise ValueError(f"unexpected graph occurrence count for {name}: {counts[name]}")

    selected_routes = 0
    inactive_routes = 0
    expert_histogram: Counter[int] = Counter()
    records_out = []
    with VerifiedTensorPayloads(catalog, model_path) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("pinned source model hash differs")
        for order, record in enumerate(records):
            tensor = catalog.get(record["weight_name"])
            selections = int(record["selection_count"])
            token_slots = int(record["source_token_slots"])
            experts = int(record["expert_count"])
            width, rows = int(record["input_width"]), int(record["output_width"])
            if (
                tensor.ggml_type_id != IQ4_NL_TYPE
                or tensor.rank != 3
                or tensor.shape != (width, rows, experts)
                or width % 32
                or int(record["weight_ggml_type_id"]) != IQ4_NL_TYPE
                or selections != 8
                or experts != 128
                or token_slots != int(header["prompt_token_count"])
                or int(record["captured_token_slot"]) != token_slots - 1
            ):
                raise ValueError(
                    f"MUL_MAT_ID dimensions differ from tensor metadata: {tensor.name}"
                )
            ids = [int(x) for x in record["expert_ids"].split(",")]
            activation = np.asarray(
                [float.fromhex(x) for x in record["activation_hex"].split(",")], dtype=np.float32
            )
            projection = np.asarray(
                [float.fromhex(x) for x in record["projection_hex"].split(",")], dtype=np.float32
            )
            if (
                len(ids) != selections
                or activation.size != width * selections
                or projection.size != rows * selections
            ):
                raise ValueError(
                    f"route vector lengths differ from captured expert dimension: {tensor.name}"
                )
            if not np.isfinite(activation).all() or not np.isfinite(projection).all():
                raise ValueError(f"non-finite captured route value: {tensor.name}")
            if any(expert < -1 or expert >= experts for expert in ids):
                raise ValueError(f"selected expert ID outside [0,{experts}): {tensor.name}")
            for slot, expert in enumerate(ids):
                if expert == -1:
                    inactive_routes += 1
                    if np.any(projection[slot * rows : (slot + 1) * rows] != 0):
                        raise ValueError(f"inactive expert route has nonzero output: {tensor.name}")
                else:
                    selected_routes += 1
                    expert_histogram[expert] += 1
            records_out.append(
                {
                    "graph_order": order,
                    "weight": tensor.name,
                    "weight_occurrence": sum(
                        r["weight_name"] == tensor.name for r in records[:order]
                    ),
                    "weight_shape": list(tensor.shape),
                    "selected_expert_ids": ids,
                    "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
                    "upstream_projection_sha256": hashlib.sha256(projection.tobytes()).hexdigest(),
                }
            )

    return {
        "pinned_llama_cpp_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "prompt": PROMPT,
        "prompt_token_count": int(header["prompt_token_count"]),
        "capture_count": len(records),
        "unique_iq4_nl_expert_tensors": len(counts),
        "all_iq4_nl_expert_tensors_observed": True,
        "selected_routes_last_prompt_token": selected_routes,
        "inactive_routes_last_prompt_token": inactive_routes,
        "unique_experts_selected": len(expert_histogram),
        "ggml_operation": "MUL_MAT_ID",
        "pinned_cpu_vec_dot_activation_type": "Q8_0",
        "full_numeric_projection_parity": False,
        "performance_claim": False,
        "records": records_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_trace(args.trace, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS IQ4_NL indexed route audit: {result['capture_count']} MUL_MAT_ID uses / "
        f"{result['unique_iq4_nl_expert_tensors']} tensors; {result['selected_routes_last_prompt_token']} active routes / "
        f"{result['unique_experts_selected']} selected experts; activation contract Q8_0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
