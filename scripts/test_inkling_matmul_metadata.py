#!/usr/bin/env python3
"""Map captured pinned Inkling graph matrix operations to GGUF/runtime metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from inkling_tensor_views import VerifiedTensorPayloads
from test_q5_k_q8_k_matvec import MODEL_SHA256, load_catalog

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "What is 1 + 1?"
FORMAT = "inkling-matmul-metadata-v1"
ASMBIN_RUNTIME_TYPES = {0: "F32", 2: "Q4_0", 8: "Q8_0"}
STANDALONE_TYPES = {13: "Q5_K"}


def parse_trace(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    lines = path.read_text().splitlines()
    if not lines or lines[0] != f"format\t{FORMAT}":
        raise ValueError("unsupported matrix metadata trace format")
    header: dict[str, str] = {}
    records: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in lines[1:]:
        key, separator, value = line.partition("\t")
        if not separator:
            raise ValueError("malformed matrix metadata field")
        if key == "record_start":
            if current is not None or value != str(len(records)):
                raise ValueError("duplicate, nested, or out-of-order matrix record")
            current = {}
            continue
        target = header if current is None else current
        if key in target:
            raise ValueError(f"duplicate matrix metadata field: {key}")
        target[key] = value
        if key == "output_ne":
            if current is None:
                raise ValueError("matrix output shape outside a record")
            records.append(current)
            current = None
    if current is not None:
        raise ValueError("unterminated matrix metadata record")
    if set(header) != {"prompt", "prompt_token_count", "last_prompt_token_id", "record_count"}:
        raise ValueError("matrix metadata header differs from expected schema")
    if int(header["record_count"]) != len(records):
        raise ValueError("matrix metadata record count mismatch")
    fields = {
        "weight_name",
        "op_id",
        "weight_type",
        "input_type",
        "output_type",
        "weight_ne",
        "input_ne",
        "output_ne",
    }
    if any(set(record) != fields for record in records):
        raise ValueError("matrix operation record fields differ from expected schema")
    return header, records


def dims4(value: str) -> tuple[int, int, int, int]:
    parts = tuple(int(item) for item in value.split(","))
    if len(parts) != 4 or any(item <= 0 for item in parts):
        raise ValueError("GGML operation dimensions must contain four positive extents")
    return parts


def summarize_records(records: list[dict[str, str]], catalog) -> dict:
    by_name = {item.name: item for item in catalog}
    type_uses: Counter = Counter()
    type_names: dict[tuple[int, str], set[str]] = defaultdict(set)
    op_uses: Counter = Counter()
    runtime_coverage: Counter = Counter()
    tensor_uses: Counter = Counter()
    generated_uses = 0
    source_uses = 0

    for index, record in enumerate(records):
        op_id = int(record["op_id"])
        if op_id not in (28, 29):
            raise ValueError(f"unexpected GGML matrix op id {op_id} at record {index}")
        op_uses["MUL_MAT" if op_id == 28 else "MUL_MAT_ID"] += 1
        weight_type = int(record["weight_type"])
        weight_dims = dims4(record["weight_ne"])
        dims4(record["input_ne"])
        dims4(record["output_ne"])
        name = record["weight_name"]
        tensor = by_name.get(name)
        if tensor is None:
            if not name.startswith("node_") or weight_type != 0:
                raise ValueError(
                    f"unmapped non-temporary weight source at graph node {index}: {name}"
                )
            generated_uses += 1
            runtime_coverage["generated FP32 intermediate"] += 1
            continue
        expected_dims = tensor.shape + (1,) * (4 - tensor.rank)
        if tensor.ggml_type_id != weight_type or expected_dims != weight_dims:
            raise ValueError(
                f"GGUF source tensor type/shape mismatch at graph node {index}: {name}"
            )
        source_uses += 1
        tensor_uses[name] += 1
        type_uses[(tensor.ggml_type_id, tensor.ggml_type_name)] += 1
        type_names[(tensor.ggml_type_id, tensor.ggml_type_name)].add(name)
        if tensor.ggml_type_id in ASMBIN_RUNTIME_TYPES:
            runtime_coverage[
                "stored format exists in Qwen3 .asmbin path; no Inkling graph registration"
            ] += 1
        elif tensor.ggml_type_id in STANDALONE_TYPES:
            runtime_coverage["standalone validation API only; not registered in model runtime"] += 1
        else:
            runtime_coverage["no current model-runtime decoder/operator registration"] += 1

    per_type = []
    for (type_id, type_name), count in sorted(type_uses.items()):
        per_type.append(
            {
                "ggml_type_id": type_id,
                "ggml_type_name": type_name,
                "graph_uses": count,
                "unique_source_tensors": len(type_names[(type_id, type_name)]),
            }
        )
    return {
        "matrix_operation_uses": len(records),
        "operation_kinds": dict(op_uses),
        "source_tensor_matrix_uses": source_uses,
        "generated_fp32_intermediate_uses": generated_uses,
        "unique_source_tensors_used": len(tensor_uses),
        "source_tensor_types": per_type,
        "runtime_coverage": dict(runtime_coverage),
        "direct_qwen3_asmbin_format_type_ids": sorted(ASMBIN_RUNTIME_TYPES),
        "standalone_operator_type_ids": sorted(STANDALONE_TYPES),
        "all_source_tensor_type_and_shape_mappings_valid": True,
        "graph_order_preserved": True,
        "records": [
            {
                "graph_order": index,
                "weight_name": row["weight_name"],
                "op": "MUL_MAT" if int(row["op_id"]) == 28 else "MUL_MAT_ID",
                "ggml_type_id": int(row["weight_type"]),
                "weight_ne": list(dims4(row["weight_ne"])),
                "input_ne": list(dims4(row["input_ne"])),
                "output_ne": list(dims4(row["output_ne"])),
            }
            for index, row in enumerate(records)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trace_bytes = args.trace.read_bytes()
    header, records = parse_trace(args.trace)
    if header["prompt"] != PROMPT:
        raise ValueError("trace prompt differs from fixed baseline prompt")
    catalog = load_catalog()
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("source model SHA256 differs from pinned artifact")
    result = summarize_records(records, catalog)
    result.update(
        {
            "pinned_llama_cpp_revision": "171527522610996f5f0acf12334e185156ca8f44",
            "model_sha256": MODEL_SHA256,
            "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
            "prompt": header["prompt"],
            "prompt_token_count": int(header["prompt_token_count"]),
            "runtime_note": "Qwen3 format availability does not register an Inkling graph or loader path",
            "model_support_claim": False,
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS matrix metadata: {result['matrix_operation_uses']} operations; "
        f"{result['source_tensor_matrix_uses']} source-tensor uses / "
        f"{result['unique_source_tensors_used']} source tensors; "
        f"{len(result['source_tensor_types'])} GGML types mapped"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
