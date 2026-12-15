#!/usr/bin/env python3
"""Build and validate a non-executable, per-tensor Inkling source-role map."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

FIELDS = (
    "shape",
    "dimensions",
    "type_id",
    "type_name",
    "offset",
    "data_offset_relative",
    "byte_size",
)


def build_role_map(
    inventory: dict, contract: dict, inventory_path: str, inventory_sha256: str
) -> dict:
    if (
        contract.get("runtime_executable") is not False
        or contract.get("tensor_records_complete") is not True
    ):
        raise ValueError("complete non-executable source contract required")
    if contract.get("record_count") != 704 or contract.get("tensor_inventory_count") != 704:
        raise ValueError("pinned 704-record contract required")
    if inventory.get("file") != contract.get("inventory_source_file"):
        raise ValueError("inventory and source contract artifact differ")
    actual = inventory.get("tensors", [])
    if len(actual) != 704 or len({item.get("name") for item in actual}) != 704:
        raise ValueError("inventory must contain 704 unique tensor records")

    families = {}
    for family in contract.get("layer_families", []):
        name = family.get("family")
        if not name or name in families or family.get("runtime_supported") is not False:
            raise ValueError("invalid, duplicate, or runtime-enabled layer family")
        if not family.get("graph_role") or not family.get("source_location"):
            raise ValueError(f"incomplete family source mapping: {name}")
        families[name] = family
    globals_by_name = {}
    for item in contract.get("global_tensors", []):
        name = item.get("name")
        if not name or name in globals_by_name or item.get("runtime_supported") is not False:
            raise ValueError("invalid, duplicate, or runtime-enabled global tensor")
        if not item.get("loader_role") or not item.get("source_location"):
            raise ValueError(f"incomplete global loader mapping: {name}")
        globals_by_name[name] = item

    contract_layer_records = {}
    for family in contract["layer_families"]:
        records = family.get("records")
        if not isinstance(records, list) or len(records) != family.get("tensor_count"):
            raise ValueError(f"incomplete per-record source contract: {family['family']}")
        for record in records:
            if record.get("name") in contract_layer_records:
                raise ValueError(f"duplicate source contract tensor: {record.get('name')}")
            contract_layer_records[record["name"]] = record
    if len(contract_layer_records) != 699:
        raise ValueError("source contract must map all 699 layer tensors")

    mappings = []
    family_layers = {name: set() for name in families}  # type: ignore[var-annotated]
    for tensor in actual:
        name = tensor["name"]
        if name.startswith("blk."):
            parts = name.split(".", 2)
            if len(parts) != 3 or not parts[1].isdigit():
                raise ValueError(f"invalid layer tensor name: {name}")
            family = families.get(parts[2])
            if family is None:
                raise ValueError(f"tensor family has no source role: {name}")
            contract_record = contract_layer_records.get(name)
            if contract_record is None:
                raise ValueError(f"tensor has no exact source contract record: {name}")
            for field in FIELDS:
                if tensor.get(field) != contract_record.get(field):
                    raise ValueError(f"layer source contract mismatch: {name} {field}")
            family_layers[parts[2]].add(int(parts[1]))
            role = family["graph_role"]
            source = family["source_location"]
            kind = "layer_graph_role"
        else:
            global_tensor = globals_by_name.get(name)
            if global_tensor is None:
                raise ValueError(f"global tensor has no loader role: {name}")
            role = global_tensor["loader_role"]
            source = global_tensor["source_location"]
            kind = "global_loader_role"
            for field in FIELDS:
                if tensor.get(field) != global_tensor.get(field):
                    raise ValueError(f"global source contract mismatch: {name} {field}")
        mappings.append(
            {
                "name": name,
                **{field: tensor[field] for field in FIELDS},
                "role_kind": kind,
                "source_role": role,
                "source_location": source,
                "runtime_supported": False,
            }
        )

    if set(globals_by_name) != {
        item["name"] for item in actual if not item["name"].startswith("blk.")
    }:
        raise ValueError("global tensor coverage differs from inventory")
    if (
        len(families) != 40
        or sum(item["tensor_count"] for item in contract["layer_families"]) != 699
    ):
        raise ValueError("pinned 40-family/699-layer contract changed")
    for family_name, family in families.items():
        if len(family_layers[family_name]) != family["tensor_count"] or family_layers[
            family_name
        ] != set(family["layers"]):
            raise ValueError(f"exact family layer coverage mismatch: {family_name}")
    result = {
        "schema": "llm.asm.inkling-tensor-role-map",
        "schema_version": 1,
        "architecture": inventory.get("architecture"),
        "source_contract_task": contract.get("task_id"),
        "source_contract_sha256": hashlib.sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "source_inventory": inventory_path,
        "source_inventory_sha256": inventory_sha256,
        "source_tensor_count": len(mappings),
        "layer_tensor_count": sum(item["role_kind"] == "layer_graph_role" for item in mappings),
        "global_tensor_count": sum(item["role_kind"] == "global_loader_role" for item in mappings),
        "mappings": mappings,
        "runtime_executable": False,
    }
    validate_role_map(result, inventory, contract)
    return result


def validate_role_map(role_map: dict, inventory: dict, contract: dict) -> None:
    if (
        role_map.get("schema") != "llm.asm.inkling-tensor-role-map"
        or role_map.get("schema_version") != 1
    ):
        raise ValueError("unsupported role-map schema")
    if role_map.get("runtime_executable") is not False:
        raise ValueError("tensor role map must remain non-executable")
    mappings = role_map.get("mappings", [])
    by_name = {item.get("name"): item for item in mappings}
    if len(by_name) != len(mappings) or set(by_name) != {
        item["name"] for item in inventory.get("tensors", [])
    }:
        raise ValueError("role-map tensor name coverage mismatch")
    families = {item["family"]: item for item in contract.get("layer_families", [])}
    globals_by_name = {item["name"]: item for item in contract.get("global_tensors", [])}
    for tensor in inventory["tensors"]:
        mapped = by_name[tensor["name"]]
        if mapped.get("runtime_supported") is not False:
            raise ValueError(f"runtime support claim is forbidden: {tensor['name']}")
        for field in FIELDS:
            if mapped.get(field) != tensor.get(field):
                raise ValueError(f"metadata mismatch: {tensor['name']} field={field}")
        if tensor["name"].startswith("blk."):
            family_name = tensor["name"].split(".", 2)[2]
            family = families.get(family_name)
            if (
                family is None
                or mapped.get("role_kind") != "layer_graph_role"
                or mapped.get("source_role") != family["graph_role"]
                or mapped.get("source_location") != family["source_location"]
            ):
                raise ValueError(f"layer source-role mismatch: {tensor['name']}")
        else:
            global_tensor = globals_by_name.get(tensor["name"])
            if (
                global_tensor is None
                or mapped.get("role_kind") != "global_loader_role"
                or mapped.get("source_role") != global_tensor["loader_role"]
                or mapped.get("source_location") != global_tensor["source_location"]
            ):
                raise ValueError(f"global source-role mismatch: {tensor['name']}")


def load_and_build(inventory_path: Path, contract_path: Path) -> dict:
    raw = inventory_path.read_bytes()
    inventory = json.loads(raw)
    contract = json.loads(contract_path.read_text())
    return build_role_map(inventory, contract, inventory_path.name, hashlib.sha256(raw).hexdigest())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("source_contract", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = load_and_build(args.inventory, args.source_contract)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['source_tensor_count']} source roles; {result['layer_tensor_count']} layer and "
        f"{result['global_tensor_count']} global tensors; runtime remains unsupported"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
