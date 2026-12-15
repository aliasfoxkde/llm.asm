#!/usr/bin/env python3
"""Audit whether layer-11 Rcur has a bounded upstream capture and tensor contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inkling_tensor_views import VerifiedTensorPayloads  # noqa: E402
from verify_inkling_q5_k_full_projection import MODEL_SHA256, load_catalog  # noqa: E402
from verify_inkling_q_clip_trace import parse_named_trace  # noqa: E402

R_WEIGHT = "blk.11.attn_rel.weight"
R_CLIP = "blk.11.attn_rel_clip.weight"
R_BIAS = "blk.11.attn_rel_bias.weight"
EXPECTED_RCUR_NAMES = ("Rcur-11", "Rcur-29", "Rcur-41")


def parse_matmul_metadata(path: Path) -> list[dict[str, str]]:
    lines = path.read_text().splitlines()
    if not lines or lines[0] != "format\tinkling-matmul-metadata-v1":
        raise ValueError("unsupported matmul metadata trace")
    records: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in lines[1:]:
        key, sep, value = line.partition("\t")
        if not sep:
            raise ValueError("malformed matmul metadata field")
        if key == "record_start":
            if current is not None or value != str(len(records)):
                raise ValueError("nested, duplicate, or unordered matmul metadata record")
            current = {}
            continue
        if current is None:
            continue
        if key in current:
            raise ValueError(f"duplicate matmul metadata field: {key}")
        current[key] = value
        if key == "output_ne":
            records.append(current)
            current = None
    if current is not None:
        raise ValueError("unterminated matmul metadata record")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--matmul-trace", type=Path, required=True)
    parser.add_argument("--rcur-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text())
    metadata = inventory["metadata"]
    expected_metadata: dict[str, object] = {
        "inkling2_loop.attention.relative_length": 16,
        "inkling2_loop.attention.relative_extent": 1024,
        "inkling2_loop.attention.relative_clip": 8.0,
        "inkling2_loop.attention.log_scale_floor": 8192,
        "inkling2_loop.attention.log_scale_alpha": 0.10000000149011612,
    }
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            raise ValueError(f"pinned metadata differs for {key}: {metadata.get(key)}")
    tensor_rows = {item["name"]: item for item in inventory["tensors"]}
    expected_tensors = {
        R_WEIGHT: ("BF16", [2304, 384], 1_769_472),
        R_CLIP: ("F32", [16, 24], 1_536),
        R_BIAS: ("F32", [16, 1024], 65_536),
    }
    for name, expected in expected_tensors.items():
        row = tensor_rows.get(name)
        if row is None or (row["type_name"], row["shape"], row["byte_size"]) != expected:
            raise ValueError(f"pinned tensor metadata differs for {name}")

    matmuls = [
        row
        for row in parse_matmul_metadata(args.matmul_trace)
        if row.get("weight_name") == R_WEIGHT
    ]
    if len(matmuls) != 3:
        raise ValueError(f"expected three BF16 R projection matrix nodes, got {len(matmuls)}")
    for row in matmuls:
        if (
            row["op_id"],
            row["weight_type"],
            row["input_type"],
            row["output_type"],
            row["weight_ne"],
            row["input_ne"],
            row["output_ne"],
        ) != ("28", "30", "0", "0", "2304,384,1,1", "2304,8,1,1", "384,8,1,1"):
            raise ValueError("R projection matmul metadata differs from expected BF16xF32 contract")

    trace_results = []
    for index, (path, expected_name) in enumerate(
        zip(args.rcur_traces, EXPECTED_RCUR_NAMES, strict=True)
    ):
        fields, values = parse_named_trace(path)
        if fields["tensor_name"] != expected_name or fields["matching_callback_nodes"] != "1":
            raise ValueError(f"Rcur named callback is absent or ambiguous: {expected_name}")
        if (
            fields["prompt"] != "What is 1 + 1?"
            or fields["prompt_token_count"] != "8"
            or fields["tensor_ne"] != "16,24,8,1"
            or fields["input0_ne"] != "16,24,8,1"
            or fields["input1_ne"] != "1,1,8,1"
            or fields["operation_id"] != "6"
        ):
            raise ValueError(f"Rcur callback shape or fixture differs for {expected_name}")
        before_tau = values["input0_hex"]
        tau = values["input1_hex"]
        output = values["output_hex"]
        if before_tau.size != 16 * 24 * 8 or output.size != before_tau.size or tau.size != 8:
            raise ValueError(f"Rcur callback value lengths differ for {expected_name}")
        if not np.array_equal(tau, np.ones(8, dtype=np.float32)):
            raise ValueError(f"Rcur tau is not the identity case for {expected_name}")
        if not np.array_equal(output, before_tau):
            raise ValueError(
                f"Rcur output differs from clip input under identity tau for {expected_name}"
            )
        trace_results.append(
            {
                "visit_index": index,
                "state_slot": (11, 29, 41)[index],
                "callback_name": expected_name,
                "trace_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "captured_values": int(output.size),
                "tau_identity": True,
                "post_clip_callback_available": True,
            }
        )

    catalog = load_catalog()
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("model hash differs from the pinned IQ3_S artifact")
        tensor_hashes = {}
        for name in (R_WEIGHT, R_CLIP, R_BIAS):
            catalog.get(name)
            digest = hashlib.sha256()
            for chunk in reader.iter_chunks(name, 1 << 20):
                digest.update(chunk)
            tensor_hashes[name] = digest.hexdigest()

    result = {
        "task": "P1.206 capture feasibility audit",
        "model_sha256": MODEL_SHA256,
        "source_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "relative_metadata": expected_metadata,
        "tensor_contracts": {
            name: {
                "type": value[0],
                "shape": value[1],
                "bytes": value[2],
                "payload_sha256": tensor_hashes[name],
            }
            for name, value in expected_tensors.items()
        },
        "bf16_projection_matmul_uses": len(matmuls),
        "post_clip_callback_visits": trace_results,
        "callback_tau_is_identity_for_positions_0_to_7": True,
        "raw_projection_values_captured": False,
        "independent_bf16_matmul_reference_exists": False,
        "next_required_work": "capture each raw BF16 MUL_MAT output/input; implement bounded BF16xF32 reference; compare clip and tau source equation",
        "full_attention_or_runtime_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS Rcur feasibility audit: three BF16 matrix nodes and three uniquely named post-clip callbacks; "
        "raw BF16 projection comparison remains the next task"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
