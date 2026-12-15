#!/usr/bin/env python3
"""Validate the pinned Inkling indexed flash-attention graph audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SLOTS = (11, 29, 41)
TABLE_NODES = ("node_2017", "node_4605", "node_7710")
SUB_NODES = ("node_2020", "node_4608", "node_7713")
FLASH_NODES = ("node_2021", "node_4609", "node_7714")
SINK_NODES = ("node_2018", "node_4606", "node_7711")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_trace(path: Path) -> tuple[dict[str, str], list[dict[str, object]]]:
    metadata: dict[str, str] = {}
    records: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split("\t")
        if line_number == 1:
            if fields != ["format", "inkling-attention-path-audit-v1"]:
                raise ValueError("unsupported attention-path trace format")
        elif fields[0] == "node":
            if len(fields) != 9:
                raise ValueError(f"malformed node record at line {line_number}")
            records.append(
                {
                    "visit": int(fields[1]),
                    "role": fields[2],
                    "op": fields[3],
                    "name": fields[4],
                    "type": fields[5],
                    "shape": fields[6],
                    "distance": int(fields[7]),
                    "sources": fields[8].split(","),
                }
            )
        elif len(fields) == 2 and fields[0] not in metadata:
            metadata[fields[0]] = fields[1]
        else:
            raise ValueError(f"malformed or duplicate metadata at line {line_number}")
    return metadata, records


def unique_record(records: list[dict[str, object]], visit: int, role: str) -> dict[str, object]:
    found = [row for row in records if row["visit"] == visit and row["role"] == role]
    if len(found) != 1:
        raise ValueError(f"expected one {role} record for visit {visit}; found {len(found)}")
    return found[0]


def validate(
    metadata: dict[str, str], records: list[dict[str, object]], model_hash: str
) -> dict[str, object]:
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("pinned source or prompt contract differs")
    if model_hash != MODEL_SHA256:
        raise ValueError("model SHA256 differs from the pinned IQ3_S artifact")
    callback_rows = [row for row in records if row["role"] == "evaluated_flash_attention_callback"]
    if (
        len(callback_rows) != 48
        or metadata.get("callback_requests") != "48"
        or metadata.get("callback_observations") != "48"
    ):
        raise ValueError("flash-attention evaluation callback coverage differs")

    visits = []
    for index, slot in enumerate(SLOTS):
        table = unique_record(records, index, "table_matmul")
        sub = unique_record(records, index, "table_sink_sub")
        sink = unique_record(records, index, "sink_operand")
        flash = unique_record(records, index, "indexed_flash_attention")
        query = unique_record(records, index, "query_operand")
        key = unique_record(records, index, "key_operand")
        value = unique_record(records, index, "value_operand")
        mask = unique_record(records, index, "attention_mask")
        zero_sink = unique_record(records, index, "zero_sink_operand")
        bias = unique_record(records, index, "relative_bias_operand")
        indices = unique_record(records, index, "relative_position_indices")
        observed = [row for row in callback_rows if row["name"] == FLASH_NODES[index]]

        expected = {
            "table": (table["op"], table["name"], table["shape"]),
            "sub": (sub["op"], sub["name"], sub["shape"]),
            "flash": (flash["op"], flash["name"], flash["shape"]),
            "q": (query["type"], query["shape"]),
            "k": (key["type"], key["shape"]),
            "v": (value["type"], value["shape"]),
            "mask": (mask["type"], mask["shape"]),
            "zero_sink": (zero_sink["type"], zero_sink["shape"]),
            "bias": (bias["op"], bias["type"], bias["shape"]),
            "indices": (indices["type"], indices["shape"]),
        }
        required = {
            "table": ("MUL_MAT", TABLE_NODES[index], "1025,24,8,1"),
            "sub": ("SUB", SUB_NODES[index], "1025,24,8,1"),
            "flash": ("FLASH_ATTN_EXT", FLASH_NODES[index], "128,24,8,1"),
            "q": ("f32", "128,8,24,1"),
            "k": ("f16", "128,256,8,1"),
            "v": ("f16", "128,256,8,1"),
            "mask": ("f16", "256,8,1,1"),
            "zero_sink": ("f32", "24,1,1,1"),
            "bias": ("SUB", "f32", "1025,24,8,1"),
            "indices": ("i32", "256,8,1,1"),
        }
        if expected != required:
            raise ValueError(f"attention tensor contract differs at visit {index}: {expected}")
        if len(observed) != 1 or observed[0]["op"] != "FLASH_ATTN_EXT":
            raise ValueError(
                f"selected fused node was not observed in evaluation callback at visit {index}"
            )
        if (flash["sources"][4], flash["sources"][6], flash["sources"][7]) != (  # type: ignore[index]
            zero_sink["name"],
            sub["name"],
            indices["name"],
        ):
            raise ValueError(f"fused sink/bias/index bindings differ at visit {index}")
        if (bias["sources"][0], sink["sources"][0]) != (TABLE_NODES[index], SINK_NODES[index]):  # type: ignore[index]
            raise ValueError(
                f"relative table or learned sink projection producer differs at visit {index}"
            )
        visits.append(
            {
                "visit_index": index,
                "state_slot": slot,
                "table_node": table["name"],
                "table_sink_sub_node": sub["name"],
                "fused_attention_node": flash["name"],
                "fused_output_shape": flash["shape"],
                "sink_source_slot": 4,
                "indexed_bias_source_slot": 6,
                "relative_position_index_source_slot": 7,
                "evaluation_callback_observed": True,
            }
        )
    return {
        "task": "P1.211",
        "source_revision": SOURCE_REVISION,
        "model_sha256": model_hash,
        "evaluation_callback_requests": int(metadata["callback_requests"]),
        "evaluation_callback_observations": int(metadata["callback_observations"]),
        "attention_uses_fused_flash_attention": True,
        "explicit_softmax_capture_is_not_the_attention_boundary": True,
        "visits": visits,
        "attention_arithmetic_validated": False,
        "full_runtime_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metadata, records = parse_trace(args.trace)
    result = validate(metadata, records, sha256_file(args.model))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS indexed FLASH_ATTN_EXT mapping: table, zero sink, mask, K/V, and position indices at slots 11/29/41"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
