#!/usr/bin/env python3
"""Verify table-minus-sink broadcast for layer-11 core visits."""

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
from audit_inkling_relative_sink_capture import parse_projection_trace  # noqa: E402
from inkling_tensor_views import VerifiedTensorPayloads  # noqa: E402
from verify_inkling_q5_k_full_projection import MODEL_SHA256, load_catalog  # noqa: E402

TABLE_NAMES = ("node_2010", "node_4598", "node_7703")
TABLE_OUTPUT_NAMES = ("node_2017", "node_4605", "node_7710")
SUB_OUTPUT_NAMES = ("node_2020", "node_4608", "node_7713")
SINK_NAME = "blk.11.attn_sink_proj.weight"


def parse_sub_trace(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            lines = stream.read().splitlines()
    else:
        lines = path.read_text().splitlines()
    if not lines or lines[0] != "format\tinkling-table-sink-sub-trace-v1":
        raise ValueError("unsupported table-sink subtraction trace")
    fields: dict[str, str] = {}
    values: dict[str, np.ndarray] = {}
    for line in lines[1:]:
        key, sep, value = line.partition("\t")
        if not sep or key in fields or key in values:
            raise ValueError("malformed or duplicate table-sink trace field")
        if key.endswith("_hex"):
            values[key] = np.asarray(
                [float.fromhex(item) for item in value.split(",")], dtype=np.float32
            )
        else:
            fields[key] = value
    expected = {
        "prompt",
        "prompt_token_count",
        "visit_index",
        "state_slot",
        "table_weight_node",
        "table_output_node",
        "output_name",
        "matching_sub_nodes_for_visits",
        "table_ne",
        "sink_ne",
        "output_ne",
    }
    if set(fields) != expected or set(values) != {
        "table_input_hex",
        "sink_input_hex",
        "output_hex",
    }:
        raise ValueError("table-sink trace schema mismatch")
    return fields, values


def broadcast_subtract(table: np.ndarray, sink: np.ndarray) -> np.ndarray:
    if table.size != 1025 * 24 * 8 or sink.size != 24 * 8:
        raise ValueError("table/sink broadcast values have unexpected lengths")
    table_rows = table.reshape(8, 24, 1025)
    sink_rows = sink.reshape(8, 24)
    return np.asarray(table_rows - sink_rows[:, :, None], dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sub-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--table-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--sink-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    catalog = load_catalog()
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("model SHA256 differs from pinned IQ3_S artifact")

    visits = []
    for index, (sub_path, table_path, sink_path) in enumerate(
        zip(args.sub_traces, args.table_traces, args.sink_traces, strict=True)
    ):
        fields, values = parse_sub_trace(sub_path)
        _table_fields, table_values = parse_projection_trace(table_path)
        _sink_fields, sink_values = parse_projection_trace(sink_path)
        expected_slot = (11, 29, 41)[index]
        if (
            fields["prompt"],
            fields["prompt_token_count"],
            fields["visit_index"],
            fields["state_slot"],
            fields["table_weight_node"],
            fields["table_output_node"],
            fields["output_name"],
            fields["matching_sub_nodes_for_visits"],
            fields["table_ne"],
            fields["sink_ne"],
            fields["output_ne"],
        ) != (
            "What is 1 + 1?",
            "8",
            str(index),
            str(expected_slot),
            TABLE_NAMES[index],
            TABLE_OUTPUT_NAMES[index],
            SUB_OUTPUT_NAMES[index],
            "1,1,1",
            "1025,24,8,1",
            "1,24,8,1",
            "1025,24,8,1",
        ):
            raise ValueError(f"table-sink SUB graph mapping differs at visit {index}")
        if (
            table_values["projection_hex"].size != 1025 * 24 * 8
            or sink_values["projection_hex"].size != 24 * 8
            or values["table_input_hex"].size != 1025 * 24 * 8
            or values["sink_input_hex"].size != 24 * 8
            or values["output_hex"].size != 1025 * 24 * 8
        ):
            raise ValueError(f"table-sink SUB captured value lengths differ at visit {index}")
        # GGML may alias a SUB destination to src0. The callback observes node
        # buffers after execution, so src0 then contains the subtraction result.
        # Bind the operands through the matching P1.209 producer captures and
        # use the SUB output capture only as the value under test.
        if not np.array_equal(values["table_input_hex"], values["output_hex"]):
            raise AssertionError(f"SUB src0 alias behavior differs at visit {index}")
        if not np.array_equal(values["sink_input_hex"], sink_values["projection_hex"]):
            raise AssertionError(
                f"SUB sink input differs from matching projection output at visit {index}"
            )
        expected_all = broadcast_subtract(
            table_values["projection_hex"], sink_values["projection_hex"]
        )
        expected_last = expected_all[7]
        actual_last = values["output_hex"].reshape(8, 24, 1025)[7]
        error = np.abs(expected_last - actual_last)
        if not np.array_equal(expected_last, actual_last):
            raise AssertionError(f"table-minus-sink differs at visit {index}: {error.max()}")
        visits.append(
            {
                "visit_index": index,
                "state_slot": expected_slot,
                "table_output_node": fields["table_output_node"],
                "sink_weight": SINK_NAME,
                "sub_output_node": fields["output_name"],
                "sub_trace_sha256": hashlib.sha256(sub_path.read_bytes()).hexdigest(),
                "table_operand_source": "P1.209 table producer capture; SUB src0 buffer aliases output after execution",
                "sub_src0_alias_matches_output": True,
                "sink_input_matches_p1_209": True,
                "final_token_values": int(actual_last.size),
                "final_token_max_absolute_error": float(error.max()),
                "final_token_bitwise_equal": True,
            }
        )

    result = {
        "task": "P1.210",
        "source_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "visits": visits,
        "all_three_visits_validated": True,
        "softmax_or_attention_claim": False,
        "full_runtime_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS table-minus-sink broadcast: slots 11/29/41; 24,600 final-token values each; bitwise exact"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
