#!/usr/bin/env python3
"""Audit captured layer-11 relative-table and sink projection graph contracts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_inkling_rcur_capture import parse_matmul_metadata  # noqa: E402
from inkling_tensor_views import VerifiedTensorPayloads  # noqa: E402
from verify_inkling_q5_k_full_projection import MODEL_SHA256, load_catalog  # noqa: E402
from verify_inkling_q_clip_trace import parse_named_trace  # noqa: E402

TABLE_WEIGHTS = ("node_2010", "node_4598", "node_7703")
SINK_WEIGHT = "blk.11.attn_sink_proj.weight"
RCUR_NAMES = ("Rcur-11", "Rcur-29", "Rcur-41")


def parse_projection_trace(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            lines = stream.read().splitlines()
    else:
        lines = path.read_text().splitlines()
    if not lines or lines[0] != "format\tinkling-mul-mat-trace-v1":
        raise ValueError("unsupported generic MUL_MAT trace")
    fields: dict[str, str] = {}
    values: dict[str, np.ndarray] = {}
    for line in lines[1:]:
        key, sep, value = line.partition("\t")
        if not sep or key in fields or key in values:
            raise ValueError("malformed or duplicate generic MUL_MAT field")
        if key.endswith("_hex"):
            values[key] = np.asarray(
                [float.fromhex(item) for item in value.split(",")], dtype=np.float32
            )
        else:
            fields[key] = value
    expected_fields = {
        "prompt",
        "prompt_token_count",
        "weight_name",
        "output_name",
        "weight_type_id",
        "requested_occurrence",
        "selected_occurrence",
        "matching_nodes_observed",
        "weight_ne",
        "activation_ne",
        "projection_ne",
    }
    if (
        set(fields) != expected_fields
        or "activation_hex" not in values
        or "projection_hex" not in values
    ):
        raise ValueError("generic MUL_MAT fields do not match the trace schema")
    return fields, values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--matmul-trace", type=Path, required=True)
    parser.add_argument("--table-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--sink-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--rcur-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text())
    rows = {item["name"]: item for item in inventory["tensors"]}
    expected = {
        "blk.11.attn_rel_bias.weight": ("F32", [16, 1024], 65_536),
        SINK_WEIGHT: ("BF16", [2304, 24], 110_592),
    }
    for name, contract in expected.items():
        row = rows.get(name)
        if row is None or (row["type_name"], row["shape"], row["byte_size"]) != contract:
            raise ValueError(f"pinned tensor contract differs for {name}")

    metadata = parse_matmul_metadata(args.matmul_trace)
    table_rows = [row for row in metadata if row["weight_name"] in TABLE_WEIGHTS]
    sink_rows = [row for row in metadata if row["weight_name"] == SINK_WEIGHT]
    if len(table_rows) != 3 or len(sink_rows) != 3:
        raise ValueError("P1.175 must contain three relative-table and three sink projection nodes")
    for index, row in enumerate(table_rows):
        if row["weight_name"] != TABLE_WEIGHTS[index] or (
            row["weight_type"],
            row["weight_ne"],
            row["input_ne"],
            row["output_ne"],
        ) != ("0", "16,1025,1,1", "16,24,8,1", "1025,24,8,1"):
            raise ValueError("relative-table matrix metadata differs from visit mapping")
    for row in sink_rows:
        if (row["weight_type"], row["weight_ne"], row["input_ne"], row["output_ne"]) != (
            "30",
            "2304,24,1,1",
            "2304,8,1,1",
            "24,8,1,1",
        ):
            raise ValueError("sink projection matrix metadata differs from BF16 source contract")

    catalog = load_catalog()
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("model SHA256 differs from pinned IQ3_S artifact")
        bias_view = catalog.get("blk.11.attn_rel_bias.weight")
        sink_view = catalog.get(SINK_WEIGHT)
        bias_payload = reader.read_range(bias_view.name, 0, bias_view.byte_size)
        sink_payload = reader.read_range(sink_view.name, 0, sink_view.byte_size)
    original_bias = np.frombuffer(bias_payload, dtype="<f4")
    expected_padded_bias = np.concatenate((original_bias, np.zeros(16, dtype=np.float32)))

    visits = []
    for index, (table_path, sink_path, rcur_path) in enumerate(
        zip(args.table_traces, args.sink_traces, args.rcur_traces, strict=True)
    ):
        table_fields, table_values = parse_projection_trace(table_path)
        sink_fields, sink_values = parse_projection_trace(sink_path)
        rcur_fields, rcur_values = parse_named_trace(rcur_path)
        table_name = TABLE_WEIGHTS[index]
        if (
            table_fields["weight_name"],
            table_fields["weight_type_id"],
            table_fields["requested_occurrence"],
            table_fields["selected_occurrence"],
            table_fields["matching_nodes_observed"],
            table_fields["weight_ne"],
            table_fields["activation_ne"],
            table_fields["projection_ne"],
        ) != (table_name, "0", "0", "0", "1", "16,1025,1,1", "16,24,8,1", "1025,24,8,1"):
            raise ValueError(f"relative-table capture identity/shape differs for visit {index}")
        if rcur_fields["tensor_name"] != RCUR_NAMES[index]:
            raise ValueError(f"Rcur/table visit mapping differs at visit {index}")
        padded_bias = table_values.get("weight_f32_hex")
        table_input = table_values["activation_hex"]
        table_output = table_values["projection_hex"]
        rcur_output = rcur_values["output_hex"]
        if (
            padded_bias is None
            or padded_bias.size != expected_padded_bias.size
            or table_input.size != rcur_output.size
            or table_output.size != 1025 * 24 * 8
        ):
            raise ValueError(
                f"relative-table captured values have unexpected size at visit {index}"
            )
        if not np.array_equal(padded_bias, expected_padded_bias):
            raise AssertionError(
                f"ggml_pad relative-bias input differs from model tensor at visit {index}"
            )
        if not np.array_equal(table_input, rcur_output):
            raise AssertionError(
                f"relative-table input differs from matching Rcur output at visit {index}"
            )

        if (
            sink_fields["weight_name"],
            sink_fields["weight_type_id"],
            sink_fields["requested_occurrence"],
            sink_fields["selected_occurrence"],
            sink_fields["matching_nodes_observed"],
            sink_fields["weight_ne"],
            sink_fields["activation_ne"],
            sink_fields["projection_ne"],
        ) != (
            SINK_WEIGHT,
            "30",
            str(index),
            str(index),
            "3",
            "2304,24,1,1",
            "2304,8,1,1",
            "24,8,1,1",
        ):
            raise ValueError(f"sink projection capture identity/shape differs for visit {index}")
        if (
            sink_values["activation_hex"].size != 2304 * 8
            or sink_values["projection_hex"].size != 24 * 8
        ):
            raise ValueError(
                f"sink projection capture values have unexpected length at visit {index}"
            )
        visits.append(
            {
                "visit_index": index,
                "state_slot": (11, 29, 41)[index],
                "relative_table_source_node": table_name,
                "relative_table_output_node": table_fields["output_name"],
                "relative_table_trace_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
                "relative_table_input_matches_r_cur": True,
                "padded_bias_matches_model_bytes": True,
                "sink_projection_trace_sha256": hashlib.sha256(sink_path.read_bytes()).hexdigest(),
                "sink_projection_output_node": sink_fields["output_name"],
                "sink_projection_activation_values": int(sink_values["activation_hex"].size),
                "sink_projection_output_values": int(sink_values["projection_hex"].size),
            }
        )

    result = {
        "task": "P1.208 capture feasibility audit",
        "source_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "relative_bias_payload_sha256": hashlib.sha256(bias_payload).hexdigest(),
        "sink_weight_payload_sha256": hashlib.sha256(sink_payload).hexdigest(),
        "relative_bias_padded_shape": [16, 1025],
        "relative_table_output_shape": [1025, 24, 8],
        "sink_projection_shape": [24, 8],
        "visits": visits,
        "raw_relative_table_math_validated": False,
        "sink_projection_math_validated": False,
        "table_minus_sink_validated": False,
        "next_required_work": "independently validate F32 relative-table matmul and BF16 sink projection, then compare their subtraction/broadcast node",
        "attention_or_runtime_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS relative-bias/sink feasibility: three padded table nodes connect to matching Rcur captures; "
        "three BF16 sink projections are captured; arithmetic validation remains next"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
