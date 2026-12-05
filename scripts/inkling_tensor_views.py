#!/usr/bin/env python3
"""Read-only, metadata-backed tensor descriptors for pinned Inkling GGUF inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

PINNED_MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PINNED_IQ3S_INVENTORY_SHA256 = "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39"


@dataclass(frozen=True)
class TensorView:
    """A source GGUF tensor range; type IDs and shapes remain in source form."""

    name: str
    shape: tuple[int, ...]
    rank: int
    ggml_type_id: int
    ggml_type_name: str
    offset: int
    data_offset_relative: int
    byte_size: int
    alignment: int
    role: str
    runtime_supported: bool = False


class InklingTensorCatalog:
    """Validated metadata views only; this class does not open model payloads."""

    def __init__(self, source: dict, architecture: dict, tensors: list[TensorView],
                 inventory_sha256: str, sidecar_sha256: str):
        self.source = source
        self.architecture = architecture
        self._tensors = {item.name: item for item in tensors}
        self.inventory_sha256 = inventory_sha256
        self.sidecar_sha256 = sidecar_sha256
        self.runtime_executable = False
        self.payloads_read = False

    @classmethod
    def from_evidence(cls, manifest: dict, inventory: dict, sidecar: dict, role_map: dict) -> "InklingTensorCatalog":
        model = manifest.get("base_model", {})
        candidate = next((item for item in manifest.get("gguf_candidates", [])
                          if item.get("file") == inventory.get("file")), None)
        if (candidate is None or inventory.get("tensor_count") != 704
                or inventory.get("architecture") != "inkling2_loop"
                or model.get("revision") != PINNED_MODEL_REVISION
                or sidecar.get("format") != "llm.asm.inkling-sidecar"
                or sidecar.get("version") != 1):
            raise ValueError("pinned Inkling model/inventory/sidecar identity is invalid")
        inv_hash = role_map.get("source_inventory_sha256")
        if (role_map.get("schema") != "llm.asm.inkling-tensor-role-map"
                or role_map.get("architecture") != "inkling2_loop"
                or role_map.get("source_tensor_count") != 704
                or role_map.get("source_inventory") != "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
                or role_map.get("source_inventory_sha256") != PINNED_IQ3S_INVENTORY_SHA256
                or role_map.get("runtime_executable") is not False
                or len(role_map.get("mappings", [])) != 704):
            raise ValueError("complete non-executable 704-record role map required")
        source = sidecar.get("source", {})
        expected_source = {
            "repository": candidate["repository"], "revision": candidate["revision"],
            "file": candidate["file"], "sha256": candidate["sha256"],
            "file_size": candidate["bytes"], "gguf_version": 3,
            "data_offset": inventory["data_offset"], "inventory_sha256": inv_hash,
        }
        if source != expected_source or inventory.get("file_size") != candidate["bytes"]:
            raise ValueError("sidecar source identity differs from pinned inventory/manifest")
        config = model.get("config", {})
        metadata_sha = hashlib.sha256(json.dumps(
            inventory.get("metadata", {}), sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        expected_architecture = {
            "name": "inkling2_loop", "model_revision": model["revision"],
            "metadata_sha256": metadata_sha, "physical_layer_count": config.get("layers"),
            "loop_start": config.get("loop_start_layer"),
            "loop_end_exclusive": config.get("loop_end_layer"),
            "loop_passes": config.get("loop_passes"),
        }
        if sidecar.get("architecture") != expected_architecture:
            raise ValueError("sidecar architecture descriptor differs from pinned metadata/config")
        if (sidecar.get("execution") != {"executable": False, "payload_transformed": False,
                                          "runtime_family_status": "unsupported"}
                or sidecar.get("unsupported_features") != [
                    "loop execution", "recurrent state", "attention", "MoE", "tokenizer execution",
                    "adapter application", "quantized tensor decoding"]):
            raise ValueError("sidecar execution and unsupported-feature declarations must remain fail-closed")
        role_by_name = {item.get("name"): item for item in role_map["mappings"]}
        source_records = {item["name"]: item for item in inventory["tensors"]}
        serialized = sidecar.get("tensors")
        if (len(role_by_name) != 704 or len(source_records) != 704
                or not isinstance(serialized, list) or len(serialized) != 704
                or set(role_by_name) != set(source_records)):
            raise ValueError("tensor inventory, role map and sidecar must cover the same 704 names")
        views: list[TensorView] = []
        seen: set[str] = set()
        ranges: list[tuple[int, int, str]] = []
        for record in serialized:
            name = record.get("source_name")
            source_record = source_records.get(name)
            role = role_by_name.get(name)
            if (source_record is None or role is None or name in seen
                    or record.get("runtime_supported") is not False or role.get("runtime_supported") is not False):
                raise ValueError(f"unknown, duplicate, or executable tensor view: {name}")
            expected = (source_record["shape"], source_record["dimensions"], source_record["type_id"],
                        source_record["type_name"], source_record["offset"],
                        source_record["data_offset_relative"], source_record["byte_size"],
                        source_record["alignment"])
            actual = (record.get("shape"), record.get("rank"), record.get("ggml_type_id"),
                      record.get("ggml_type_name"), record.get("source_offset"),
                      record.get("data_offset_relative"), record.get("byte_size"), record.get("alignment"))
            if actual != expected:
                raise ValueError(f"sidecar tensor descriptor differs from source inventory: {name}")
            role_expected = (source_record["shape"], source_record["dimensions"], source_record["type_id"],
                             source_record["type_name"], source_record["offset"],
                             source_record["data_offset_relative"], source_record["byte_size"])
            role_actual = tuple(role.get(key) for key in
                                ("shape", "dimensions", "type_id", "type_name", "offset",
                                 "data_offset_relative", "byte_size"))
            if role_actual != role_expected:
                raise ValueError(f"tensor role map differs from source inventory: {name}")
            offset, size = record["source_offset"], record["byte_size"]
            if (size <= 0 or offset != source["data_offset"] + record["data_offset_relative"]
                    or offset < source["data_offset"] or offset + size > source["file_size"]):
                raise ValueError(f"tensor payload range is outside the pinned GGUF: {name}")
            seen.add(name)
            ranges.append((offset, offset + size, name))
            views.append(TensorView(
                name=name, shape=tuple(record["shape"]), rank=record["rank"],
                ggml_type_id=record["ggml_type_id"], ggml_type_name=record["ggml_type_name"],
                offset=offset, data_offset_relative=record["data_offset_relative"], byte_size=size,
                alignment=record["alignment"], role=role.get("source_role", "unassigned"),
            ))
        ranges.sort()
        if any(cur[0] < prior[1] for prior, cur in zip(ranges, ranges[1:])):
            raise ValueError("tensor payload ranges overlap")
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        return cls(source, sidecar["architecture"], views, inv_hash, hashlib.sha256(canonical(sidecar)).hexdigest())

    def get(self, name: str) -> TensorView:
        try:
            return self._tensors[name]
        except KeyError as exc:
            raise KeyError(f"tensor is not present in the pinned Inkling sidecar: {name}") from exc

    def __len__(self) -> int:
        return len(self._tensors)

    def __iter__(self) -> Iterator[TensorView]:
        return iter(self._tensors.values())

    def summary(self) -> dict:
        return {
            "schema": "llm.asm.inkling-tensor-view-catalog",
            "schema_version": 1,
            "source_file": self.source["file"],
            "source_sha256": self.source["sha256"],
            "inventory_sha256": self.inventory_sha256,
            "sidecar_sha256": self.sidecar_sha256,
            "tensor_count": len(self._tensors),
            "raw_ggml_type_ids": sorted({item.ggml_type_id for item in self._tensors.values()}),
            "runtime_executable": self.runtime_executable,
            "payloads_read": self.payloads_read,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "inventory", "sidecar", "role_map", "out"):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    args = parser.parse_args()
    catalog = InklingTensorCatalog.from_evidence(*(json.loads(path.read_text()) for path in
        (args.manifest, args.inventory, args.sidecar, args.role_map)))
    args.out.write_text(json.dumps(catalog.summary(), indent=2) + "\n")
    print(f"PASS: {len(catalog)} pinned tensor views validated; no payload was read")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
