#!/usr/bin/env python3
"""Validate source-backed Inkling graph roles against the pinned tensor inventory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate(contract: dict, inventory_summary: dict) -> dict:
    if contract.get("runtime_executable") is not False:
        raise ValueError("source contract must remain non-executable")
    entries = contract.get("layer_families", [])
    by_name = {item.get("family"): item for item in entries}
    if None in by_name or len(by_name) != len(entries):
        raise ValueError("missing or duplicate family contract")
    expected = {name.removeprefix("blk.*."): count for name, count in
                inventory_summary["family_counts"].items() if name != "global"}
    if set(by_name) != set(expected):
        raise ValueError(f"family coverage mismatch: missing={set(expected)-set(by_name)}, "
                         f"extra={set(by_name)-set(expected)}")
    for family, count in expected.items():
        item = by_name[family]
        if item.get("tensor_count") != count:
            raise ValueError(f"tensor count mismatch for {family}")
        if not item.get("graph_role") or not item.get("source_location"):
            raise ValueError(f"missing graph role/source for {family}")
        if item.get("runtime_supported") is not False:
            raise ValueError(f"runtime support must remain false for {family}")
        layers = item.get("layers")
        if not isinstance(layers, list) or len(layers) != count or len(set(layers)) != count:
            raise ValueError(f"layer coverage mismatch for {family}")
    if len(entries) != 40 or inventory_summary.get("tensor_count") != 704:
        raise ValueError("pinned inventory shape changed; review contract")
    if contract.get("unmapped_global_tensor_count") != inventory_summary.get("global_tensor_count"):
        raise ValueError("global tensor inventory count mismatch")
    return {"layer_families": len(entries), "layer_tensors": sum(expected.values()),
            "global_tensors_unmapped": inventory_summary["global_tensor_count"],
            "runtime_executable": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("inventory_summary", type=Path)
    args = parser.parse_args()
    result = validate(json.loads(args.contract.read_text()), json.loads(args.inventory_summary.read_text()))
    print(f"PASS: {result['layer_families']} families / {result['layer_tensors']} layer tensors; "
          f"{result['global_tensors_unmapped']} global names unresolved; runtime remains unsupported")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
