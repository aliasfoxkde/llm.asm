#!/usr/bin/env python3
"""Validate relative-bias table and sink projection math for layer 11."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_inkling_relative_sink_capture import parse_projection_trace  # noqa: E402
from inkling_tensor_views import VerifiedTensorPayloads  # noqa: E402
from verify_inkling_q5_k_full_projection import MODEL_SHA256, load_catalog  # noqa: E402
from verify_inkling_q_clip_trace import parse_named_trace  # noqa: E402
from verify_inkling_rcur_projection import bf16_f32_projection  # noqa: E402

TABLE_WEIGHT_NAMES = ("node_2010", "node_4598", "node_7703")
SINK_WEIGHT_NAME = "blk.11.attn_sink_proj.weight"
RCUR_NAMES = ("Rcur-11", "Rcur-29", "Rcur-41")
PROMPT = "What is 1 + 1?"
TABLE_TOLERANCE = 1e-4
SINK_TOLERANCE = 2e-4


def f32_table_projection(weight: np.ndarray, activation: np.ndarray) -> np.ndarray:
    if weight.shape != (1025, 16) or activation.shape != (24, 16):
        raise ValueError("relative table weight/activation shape mismatch")
    products = weight.astype(np.float64)[None, :, :] * activation.astype(np.float64)[:, None, :]
    return np.asarray(np.sum(products, axis=2, dtype=np.float64), dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--table-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--sink-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--rcur-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    catalog = load_catalog()
    bias = catalog.get("blk.11.attn_rel_bias.weight")
    sink = catalog.get(SINK_WEIGHT_NAME)
    if (bias.ggml_type_id, bias.shape, bias.byte_size) != (0, (16, 1024), 65_536):
        raise ValueError("relative-bias model tensor metadata differs from pinned contract")
    if (sink.ggml_type_id, sink.shape, sink.byte_size) != (30, (2304, 24), 110_592):
        raise ValueError("sink projection model tensor metadata differs from pinned contract")
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("model SHA256 differs from pinned IQ3_S artifact")
        bias_payload = reader.read_range(bias.name, 0, bias.byte_size)
        sink_payload = reader.read_range(sink.name, 0, sink.byte_size)
    bias_values = np.frombuffer(bias_payload, dtype="<f4")
    expected_bias_operand = np.concatenate((bias_values, np.zeros(16, dtype=np.float32)))

    visits = []
    for index, (table_path, sink_path, rcur_path) in enumerate(
        zip(args.table_traces, args.sink_traces, args.rcur_traces, strict=True)
    ):
        table_fields, table_values = parse_projection_trace(table_path)
        sink_fields, sink_values = parse_projection_trace(sink_path)
        rcur_fields, rcur_values = parse_named_trace(rcur_path)
        if (
            table_fields["weight_name"] != TABLE_WEIGHT_NAMES[index]
            or table_fields["weight_type_id"] != "0"
            or table_fields["weight_ne"] != "16,1025,1,1"
            or table_fields["activation_ne"] != "16,24,8,1"
            or table_fields["projection_ne"] != "1025,24,8,1"
        ):
            raise ValueError(f"relative-table trace contract differs at visit {index}")
        if rcur_fields["tensor_name"] != RCUR_NAMES[index]:
            raise ValueError(f"Rcur visit mapping differs at visit {index}")
        weight_values = table_values["weight_f32_hex"]
        activation_values = table_values["activation_hex"]
        table_output = table_values["projection_hex"]
        if (
            weight_values.size != expected_bias_operand.size
            or activation_values.size != 16 * 24 * 8
            or table_output.size != 1025 * 24 * 8
        ):
            raise ValueError(f"relative-table trace value count differs at visit {index}")
        if not np.array_equal(weight_values, expected_bias_operand):
            raise AssertionError(
                f"padded relative-bias operand differs from source at visit {index}"
            )
        if not np.array_equal(activation_values, rcur_values["output_hex"]):
            raise AssertionError(f"relative-table input differs from Rcur output at visit {index}")
        activation_last = activation_values.reshape(8, 24, 16)[7]
        expected_table = f32_table_projection(weight_values.reshape(1025, 16), activation_last)
        actual_table = table_output.reshape(8, 24, 1025)[7]
        table_error = np.abs(expected_table - actual_table)
        if np.any(table_error > TABLE_TOLERANCE):
            raise AssertionError(
                f"relative-table F32 matmul mismatch at visit {index}: {table_error.max()}"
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
            SINK_WEIGHT_NAME,
            "30",
            str(index),
            str(index),
            "3",
            "2304,24,1,1",
            "2304,8,1,1",
            "24,8,1,1",
        ):
            raise ValueError(f"sink projection trace contract differs at visit {index}")
        sink_activation = sink_values["activation_hex"].reshape(8, 2304)[7]
        sink_output = sink_values["projection_hex"].reshape(8, 24)[7]
        expected_sink = bf16_f32_projection(sink_payload, sink_activation, rows=24, columns=2304)
        sink_error = np.abs(expected_sink - sink_output)
        if np.any(sink_error > SINK_TOLERANCE):
            raise AssertionError(
                f"sink BF16 projection mismatch at visit {index}: {sink_error.max()}"
            )

        visits.append(
            {
                "visit_index": index,
                "state_slot": (11, 29, 41)[index],
                "relative_table_output_node": table_fields["output_name"],
                "relative_table_trace_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
                "relative_table_final_token_values": int(actual_table.size),
                "relative_table_max_absolute_error": float(table_error.max()),
                "relative_table_tolerance": TABLE_TOLERANCE,
                "sink_projection_output_node": sink_fields["output_name"],
                "sink_trace_sha256": hashlib.sha256(sink_path.read_bytes()).hexdigest(),
                "sink_final_token_values": int(sink_output.size),
                "sink_projection_max_absolute_error": float(sink_error.max()),
                "sink_tolerance": SINK_TOLERANCE,
            }
        )

    result = {
        "task": "P1.209",
        "source_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "relative_bias_payload_sha256": hashlib.sha256(bias_payload).hexdigest(),
        "sink_weight_payload_sha256": hashlib.sha256(sink_payload).hexdigest(),
        "bf16_activation_rounding": "round-to-nearest-even, pinned GGML conversion",
        "visits": visits,
        "all_three_visits_validated": True,
        "table_minus_sink_validated": False,
        "attention_or_runtime_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS relative-table and sink projection math: "
        + "; ".join(
            f"slot {row['state_slot']} table {row['relative_table_max_absolute_error']:.7g}, "
            f"sink {row['sink_projection_max_absolute_error']:.7g}"
            for row in visits
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
