#!/usr/bin/env python3
"""Validate raw layer-0 fused attention against an independent dense F64 reference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import cast

import numpy as np
from verify_inkling_flash_attn import (
    MODEL_SHA256,
    SOURCE_REVISION,
    _tensor,
    dense_reference,
    parse_capture,
    sha256_file,
)

SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
CONTRACTS = {
    "relative_table": ("f32", (1025, 24, 8, 1)),
    "learned_sink": ("f32", (1, 24, 8, 1)),
    "relative_bias": ("f32", (1025, 24, 8, 1)),
    "query": ("f32", (128, 8, 24, 1)),
    "key": ("f16", (128, 256, 8, 1)),
    "value": ("f16", (128, 256, 8, 1)),
    "mask": ("f16", (256, 8, 1, 1)),
    "sink": ("f32", (24, 1, 1, 1)),
    "relative_indices": ("i32", (256, 8, 1, 1)),
    "output": ("f32", (128, 24, 8, 1)),
}


def tensor_record(visit: dict[str, object], name: str) -> dict[str, object]:
    record = visit["tensors"].get(name)  # type: ignore[attr-defined]
    if record is None:
        raise ValueError(f"missing captured {name} tensor")
    return record  # type: ignore[no-any-return]


def validate(
    metadata: dict[str, str],
    visits: list[dict[str, object]],
    model_hash: str,
    source_hash: str,
    atol: float,
) -> dict[str, object]:
    if model_hash != MODEL_SHA256 or source_hash != SOURCE_FILE_SHA256:
        raise ValueError("pinned model or source file SHA256 differs")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
    ):
        raise ValueError("pinned source or fixed-prompt contract differs")
    if len(visits) != 1:
        raise ValueError(f"expected one layer-0 attention visit, found {len(visits)}")
    visit = visits[0]
    if visit.get("callback_requests") != "48" or visit.get("callback_observations") != "48":
        raise ValueError("full fused-attention callback coverage differs")
    if (visit.get("visit_index"), visit.get("state_slot"), visit.get("flash_node")) != (
        0,
        "0",
        "node_69",
    ):
        raise ValueError(
            "selected fused-attention node is not the pinned physical layer-0 instance"
        )
    for name, (type_name, shape) in CONTRACTS.items():
        record = tensor_record(visit, name)
        if record["type"] != type_name or record["shape"] != shape:
            raise ValueError(f"{name} type/shape differs: {record['type']} {record['shape']}")
        if type_name != "i32":
            values = cast("np.ndarray", record["values"])
            if name == "mask":
                if np.isposinf(values).any():
                    raise ValueError("mask contains positive infinity")
            elif not np.isfinite(values).all():
                raise ValueError(f"{name} contains non-finite values")
    indices = tensor_record(visit, "relative_indices")["values"]
    if np.any((indices < 0) | (indices >= 1025)):  # type: ignore[operator]
        raise ValueError("relative-position indices exceed the 1025-entry table")
    sink = _tensor(visit, "sink", "f32", CONTRACTS["sink"][1])
    if not np.array_equal(sink, np.zeros_like(sink)):
        raise ValueError("fused attention's zero sink contains a nonzero value")

    table = _tensor(visit, "relative_table", "f32", CONTRACTS["relative_table"][1])[0]
    learned_sink = _tensor(visit, "learned_sink", "f32", CONTRACTS["learned_sink"][1])[0]
    bias = _tensor(visit, "relative_bias", "f32", CONTRACTS["relative_bias"][1])[0]
    subtraction = table - learned_sink
    subtraction_error = np.abs(subtraction - bias)
    max_subtraction_error = float(np.max(subtraction_error))
    if max_subtraction_error != 0.0:
        raise AssertionError(f"table-minus-learned-sink mismatch: {max_subtraction_error}")

    scale = float.fromhex(visit["scale_hex"])  # type: ignore[arg-type]
    max_bias = float.fromhex(visit["max_bias_hex"])  # type: ignore[arg-type]
    softcap = float.fromhex(visit["logit_softcap_hex"])  # type: ignore[arg-type]
    if not math.isclose(
        scale, float(np.float32(1.0 / math.sqrt(128.0))), rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(f"attention scale differs: {scale}")
    if max_bias != 0.0 or softcap != 0.0 or int(visit["flash_precision"]) != 10:  # type: ignore[call-overload]
        raise ValueError("flash-attention bias, softcap, precision, or context contract differs")

    actual = _tensor(visit, "output", "f32", CONTRACTS["output"][1])[0]
    expected = dense_reference(visit)
    error = np.abs(actual - expected)
    max_error = float(np.max(error))
    mean_error = float(np.mean(error))
    if max_error > atol:
        raise AssertionError(f"layer-0 fused attention differs from dense F64 oracle: {max_error}")
    return {
        "task": "P1.366",
        "result": "PASS layer-0 FLASH_ATTN_EXT vs independent dense F64 reference",
        "source_revision": SOURCE_REVISION,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "source_file_sha256": source_hash,
        "model_sha256": model_hash,
        "visit_index": 0,
        "state_slot": 0,
        "flash_node": visit["flash_node"],
        "callback_requests": 48,
        "callback_observations": 48,
        "output_elements": int(actual.size),
        "attention_max_absolute_error": max_error,
        "attention_mean_absolute_error": mean_error,
        "n_kv_max_parameter": int(visit["n_kv_max"]),  # type: ignore[call-overload]
        "table_sink_subtraction_max_absolute_error": max_subtraction_error,
        "absolute_tolerance": atol,
        "all_nonmask_float_tensors_finite": True,
        "mask_nonfinite_sentinels_used_for_invalid_positions": bool(
            (~np.isfinite(cast("np.ndarray", tensor_record(visit, "mask")["values"]))).any()
        ),
        "zero_sink_exactly_zero": True,
        "full_runtime_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-sha256")
    parser.add_argument("--source-file", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=5e-4)
    args = parser.parse_args()
    if (args.model is None) == (args.model_sha256 is None):
        parser.error("provide exactly one of --model or --model-sha256")
    if (args.source_file is None) == (args.source_sha256 is None):
        parser.error("provide exactly one of --source-file or --source-sha256")
    model_hash = sha256_file(args.model) if args.model else args.model_sha256
    source_hash = sha256_file(args.source_file) if args.source_file else args.source_sha256
    metadata, visits = parse_capture(args.capture)
    result = validate(metadata, visits, model_hash, source_hash, args.atol)
    result["capture_sha256"] = sha256_file(args.capture)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS P1.366 layer-0 fused attention vs dense F64 oracle; max abs error "
        f"{result['attention_max_absolute_error']:.6g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
