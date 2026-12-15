#!/usr/bin/env python3
"""Validate Inkling loop controller/query tensor descriptors against source shapes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONTROLLERS = ("q", "k", "v", "ffn")


def validate_inventory(inventory: dict, model_manifest: dict) -> dict:
    candidates = model_manifest.get("gguf_candidates", [])
    candidate = next(
        (item for item in candidates if item.get("file") == inventory.get("file")), None
    )
    if candidate is None:
        raise ValueError("inventory file is not a pinned GGUF candidate")
    if candidate.get("bytes") != inventory.get("file_size"):
        raise ValueError("inventory file size differs from pinned candidate")

    config = model_manifest["base_model"]["config"]
    metadata = inventory.get("metadata", {})
    architecture = inventory.get("architecture", metadata.get("general.architecture"))
    if architecture != "inkling2_loop":
        raise ValueError("unsupported architecture")

    physical_layers = config["layers"]
    hidden = config["hidden_size"]
    start = config["loop_start_layer"]
    end = config["loop_end_layer"]
    passes = config["loop_passes"]
    rank = metadata.get("inkling2_loop.loop.gate_rank")
    expected_scalars = {
        "inkling2_loop.block_count": physical_layers,
        "inkling2_loop.embedding_length": hidden,
        "inkling2_loop.loop.start": start,
        "inkling2_loop.loop.end": end,
        "inkling2_loop.loop.count": passes,
    }
    for key, expected_value in expected_scalars.items():
        if metadata.get(key) != expected_value:
            raise ValueError(f"GGUF metadata mismatch for {key}")
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError("missing or invalid GGUF loop gate rank")
    if metadata.get("inkling2_loop.loop.varying") is not False:
        raise ValueError("only fixed-count loops are supported")

    expected: dict[str, tuple[list[int], int]] = {}
    for layer in range(start, end):
        prefix = f"blk.{layer}.loop_"
        expected[prefix + "msg_query.weight"] = ([hidden, len(CONTROLLERS)], 0)
        for controller in CONTROLLERS:
            expected[prefix + f"{controller}_ctrl_down.weight"] = ([2 * hidden, rank], 0)
            expected[prefix + f"{controller}_ctrl_gain.weight"] = ([rank, hidden], 0)
            expected[prefix + f"{controller}_ctrl_forget.weight"] = ([rank, hidden], 0)

    tensors = inventory.get("tensors", [])
    by_name = {tensor["name"]: tensor for tensor in tensors}
    if len(by_name) != len(tensors):
        raise ValueError("duplicate tensor names in inventory")
    actual_loop_names = {name for name in by_name if ".loop_" in name}
    expected_names = set(expected)
    missing = sorted(expected_names - actual_loop_names)
    extra = sorted(actual_loop_names - expected_names)
    if missing or extra:
        raise ValueError(
            f"loop tensor inventory mismatch: missing={len(missing)} extra={len(extra)}"
        )

    for name, (shape, type_id) in expected.items():
        tensor = by_name[name]
        if tensor.get("shape") != shape or tensor.get("type_id") != type_id:
            raise ValueError(f"tensor descriptor mismatch for {name}")

    return {
        "file": candidate["file"],
        "tensor_count": len(expected),
        "core_layers": end - start,
        "gate_rank": rank,
        "hidden_size": hidden,
        "controllers_per_layer": len(CONTROLLERS),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("model_manifest", type=Path)
    args = parser.parse_args()
    result = validate_inventory(
        json.loads(args.inventory.read_text()),
        json.loads(args.model_manifest.read_text()),
    )
    print(
        f"PASS: {result['tensor_count']} F32 loop query/controller tensors match "
        f"across {result['core_layers']} core layers (hidden={result['hidden_size']}, "
        f"gate_rank={result['gate_rank']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
