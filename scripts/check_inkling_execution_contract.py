#!/usr/bin/env python3
"""Validate source-backed Inkling graph roles against the pinned tensor inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate(contract: dict, inventory_summary: dict, full_inventory: dict | None = None) -> dict:
    if contract.get("runtime_executable") is not False:
        raise ValueError("source contract must remain non-executable")
    entries = contract.get("layer_families", [])
    by_name = {item.get("family"): item for item in entries}
    if None in by_name or len(by_name) != len(entries):
        raise ValueError("missing or duplicate family contract")
    expected = {
        name.removeprefix("blk.*."): count
        for name, count in inventory_summary["family_counts"].items()
        if name != "global"
    }
    if set(by_name) != set(expected):
        raise ValueError(
            f"family coverage mismatch: missing={set(expected) - set(by_name)}, "
            f"extra={set(by_name) - set(expected)}"
        )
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
    if full_inventory is None:
        if contract.get("global_tensors"):
            raise ValueError("full inventory required to validate mapped global tensors")
        if contract.get("unmapped_global_tensor_count") != inventory_summary.get(
            "global_tensor_count"
        ):
            raise ValueError("global tensor inventory count mismatch")
        global_result = {"global_tensors_unmapped": inventory_summary["global_tensor_count"]}
    else:
        actual_globals = {
            item["name"]: item
            for item in full_inventory.get("tensors", [])
            if not item["name"].startswith("blk.")
        }
        contracted_globals = {item.get("name"): item for item in contract.get("global_tensors", [])}
        if len(actual_globals) != inventory_summary.get("global_tensor_count"):
            raise ValueError("global tensor inventory count mismatch")
        if set(actual_globals) != set(contracted_globals):
            raise ValueError("global tensor name coverage mismatch")
        for name, actual in actual_globals.items():
            mapped = contracted_globals[name]
            for field in (
                "shape",
                "dimensions",
                "type_id",
                "type_name",
                "offset",
                "data_offset_relative",
                "byte_size",
            ):
                if mapped.get(field) != actual.get(field):
                    raise ValueError(f"global tensor metadata mismatch: {name} field={field}")
            if not mapped.get("loader_role") or not mapped.get("source_location"):
                raise ValueError(f"missing loader role/source for {name}")
            if mapped.get("runtime_supported") is not False:
                raise ValueError(f"runtime support must remain false for {name}")
        if contract.get("unmapped_global_tensor_count") != 0:
            raise ValueError("global tensor records remain unmapped")
        global_result = {"global_tensors_mapped": len(actual_globals)}
        if contract.get("tensor_records_complete"):
            if full_inventory.get("file") != contract.get("inventory_source_file"):
                raise ValueError("complete contract names a different inventory artifact")
            actual_layers = {
                item["name"]: item
                for item in full_inventory.get("tensors", [])
                if item["name"].startswith("blk.")
            }
            contracted_layers = {}
            for family in entries:
                records = family.get("records")
                if not isinstance(records, list) or len(records) != family["tensor_count"]:
                    raise ValueError(f"incomplete tensor records for {family['family']}")
                for record in records:
                    name = record.get("name")
                    if name in contracted_layers:
                        raise ValueError(f"duplicate tensor record: {name}")
                    contracted_layers[name] = record
            if set(actual_layers) != set(contracted_layers):
                raise ValueError("layer tensor record coverage mismatch")
            fields = (
                "shape",
                "dimensions",
                "type_id",
                "type_name",
                "offset",
                "data_offset_relative",
                "byte_size",
            )
            for name, actual in actual_layers.items():
                record = contracted_layers[name]
                family_name = name.split(".", 2)[2]
                owner = by_name.get(family_name)
                if owner is None or name not in {item["name"] for item in owner["records"]}:
                    raise ValueError(f"tensor record assigned to wrong family: {name}")
                for field in fields:
                    if record.get(field) != actual.get(field):
                        raise ValueError(f"layer tensor metadata mismatch: {name} field={field}")
            if contract.get("record_count") != len(actual_layers) + len(actual_globals):
                raise ValueError("complete tensor record count mismatch")
            global_result["tensor_records"] = contract["record_count"]
    return {
        "layer_families": len(entries),
        "layer_tensors": sum(expected.values()),
        **global_result,
        "runtime_executable": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("inventory_summary", type=Path)
    parser.add_argument("full_inventory", type=Path, nargs="?")
    args = parser.parse_args()
    full_inventory = json.loads(args.full_inventory.read_text()) if args.full_inventory else None
    result = validate(
        json.loads(args.contract.read_text()),
        json.loads(args.inventory_summary.read_text()),
        full_inventory,
    )
    global_status = (
        f"{result['global_tensors_mapped']} global records mapped"
        if "global_tensors_mapped" in result
        else f"{result['global_tensors_unmapped']} global names unresolved"
    )
    print(
        f"PASS: {result['layer_families']} families / {result['layer_tensors']} layer tensors; "
        f"{global_status}; runtime remains unsupported"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
