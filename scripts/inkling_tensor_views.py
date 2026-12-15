#!/usr/bin/env python3
"""Read-only, metadata-backed tensor descriptors for pinned Inkling GGUF inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import (
    BinaryIO,
    Self,  # type: ignore[attr-defined]
)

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

    def __init__(
        self,
        source: dict,
        architecture: dict,
        tensors: list[TensorView],
        inventory_sha256: str,
        sidecar_sha256: str,
    ):
        self.source = source
        self.architecture = architecture
        self._tensors = {item.name: item for item in tensors}
        self.inventory_sha256 = inventory_sha256
        self.sidecar_sha256 = sidecar_sha256
        self.runtime_executable = False
        self.payloads_read = False

    @classmethod
    def from_evidence(
        cls, manifest: dict, inventory: dict, sidecar: dict, role_map: dict
    ) -> InklingTensorCatalog:
        model = manifest.get("base_model", {})
        candidate = next(
            (
                item
                for item in manifest.get("gguf_candidates", [])
                if item.get("file") == inventory.get("file")
            ),
            None,
        )
        if (
            candidate is None
            or inventory.get("tensor_count") != 704
            or inventory.get("architecture") != "inkling2_loop"
            or model.get("revision") != PINNED_MODEL_REVISION
            or sidecar.get("format") != "llm.asm.inkling-sidecar"
            or sidecar.get("version") != 1
        ):
            raise ValueError("pinned Inkling model/inventory/sidecar identity is invalid")
        if (
            role_map.get("schema") != "llm.asm.inkling-tensor-role-map"
            or role_map.get("architecture") != "inkling2_loop"
            or role_map.get("source_tensor_count") != 704
            or role_map.get("source_inventory")
            != "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
            or role_map.get("source_inventory_sha256") != PINNED_IQ3S_INVENTORY_SHA256
            or role_map.get("runtime_executable") is not False
            or len(role_map.get("mappings", [])) != 704
        ):
            raise ValueError("complete non-executable 704-record role map required")
        inv_hash = role_map["source_inventory_sha256"]
        source = sidecar.get("source", {})
        expected_source = {
            "repository": candidate["repository"],
            "revision": candidate["revision"],
            "file": candidate["file"],
            "sha256": candidate["sha256"],
            "file_size": candidate["bytes"],
            "gguf_version": 3,
            "data_offset": inventory["data_offset"],
            "inventory_sha256": inv_hash,
        }
        if source != expected_source or inventory.get("file_size") != candidate["bytes"]:
            raise ValueError("sidecar source identity differs from pinned inventory/manifest")
        config = model.get("config", {})
        metadata_sha = hashlib.sha256(
            json.dumps(
                inventory.get("metadata", {}), sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        expected_architecture = {
            "name": "inkling2_loop",
            "model_revision": model["revision"],
            "metadata_sha256": metadata_sha,
            "physical_layer_count": config.get("layers"),
            "loop_start": config.get("loop_start_layer"),
            "loop_end_exclusive": config.get("loop_end_layer"),
            "loop_passes": config.get("loop_passes"),
        }
        if sidecar.get("architecture") != expected_architecture:
            raise ValueError("sidecar architecture descriptor differs from pinned metadata/config")
        if sidecar.get("execution") != {
            "executable": False,
            "payload_transformed": False,
            "runtime_family_status": "unsupported",
        } or sidecar.get("unsupported_features") != [
            "loop execution",
            "recurrent state",
            "attention",
            "MoE",
            "tokenizer execution",
            "adapter application",
            "quantized tensor decoding",
        ]:
            raise ValueError(
                "sidecar execution and unsupported-feature declarations must remain fail-closed"
            )
        role_by_name = {item.get("name"): item for item in role_map["mappings"]}
        source_records = {item["name"]: item for item in inventory["tensors"]}
        serialized = sidecar.get("tensors")
        if (
            len(role_by_name) != 704
            or len(source_records) != 704
            or not isinstance(serialized, list)
            or len(serialized) != 704
            or set(role_by_name) != set(source_records)
        ):
            raise ValueError("tensor inventory, role map and sidecar must cover the same 704 names")
        views: list[TensorView] = []
        seen: set[str] = set()
        ranges: list[tuple[int, int, str]] = []
        for record in serialized:
            name = record.get("source_name")
            source_record = source_records.get(name)
            role = role_by_name.get(name)
            if (
                source_record is None
                or role is None
                or name in seen
                or record.get("runtime_supported") is not False
                or role.get("runtime_supported") is not False
            ):
                raise ValueError(f"unknown, duplicate, or executable tensor view: {name}")
            expected = (
                source_record["shape"],
                source_record["dimensions"],
                source_record["type_id"],
                source_record["type_name"],
                source_record["offset"],
                source_record["data_offset_relative"],
                source_record["byte_size"],
                source_record["alignment"],
            )
            actual = (
                record.get("shape"),
                record.get("rank"),
                record.get("ggml_type_id"),
                record.get("ggml_type_name"),
                record.get("source_offset"),
                record.get("data_offset_relative"),
                record.get("byte_size"),
                record.get("alignment"),
            )
            if actual != expected:
                raise ValueError(f"sidecar tensor descriptor differs from source inventory: {name}")
            role_expected = (
                source_record["shape"],
                source_record["dimensions"],
                source_record["type_id"],
                source_record["type_name"],
                source_record["offset"],
                source_record["data_offset_relative"],
                source_record["byte_size"],
            )
            role_actual = tuple(
                role.get(key)
                for key in (
                    "shape",
                    "dimensions",
                    "type_id",
                    "type_name",
                    "offset",
                    "data_offset_relative",
                    "byte_size",
                )
            )
            if role_actual != role_expected:
                raise ValueError(f"tensor role map differs from source inventory: {name}")
            offset, size = record["source_offset"], record["byte_size"]
            if (
                size <= 0
                or offset != source["data_offset"] + record["data_offset_relative"]
                or offset < source["data_offset"]
                or offset + size > source["file_size"]
            ):
                raise ValueError(f"tensor payload range is outside the pinned GGUF: {name}")
            seen.add(name)
            ranges.append((offset, offset + size, name))
            views.append(
                TensorView(
                    name=name,
                    shape=tuple(record["shape"]),
                    rank=record["rank"],
                    ggml_type_id=record["ggml_type_id"],
                    ggml_type_name=record["ggml_type_name"],
                    offset=offset,
                    data_offset_relative=record["data_offset_relative"],
                    byte_size=size,
                    alignment=record["alignment"],
                    role=role.get("source_role", "unassigned"),
                )
            )
        ranges.sort()
        if any(cur[0] < prior[1] for prior, cur in pairwise(ranges)):
            raise ValueError("tensor payload ranges overlap")

        def canonical(value):
            return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

        return cls(
            source,
            sidecar["architecture"],
            views,
            inv_hash,
            hashlib.sha256(canonical(sidecar)).hexdigest(),
        )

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


class VerifiedTensorPayloads:
    """Read bounded raw byte ranges after verifying the complete pinned source file."""

    def __init__(
        self, catalog: InklingTensorCatalog, path: str | Path, hash_block_bytes: int = 8 << 20
    ):
        if hash_block_bytes <= 0:
            raise ValueError("hash block size must be positive")
        self.catalog = catalog
        self.path = Path(path)
        self._file = self.path.open("rb")
        assert isinstance(self._file, BinaryIO)
        stat = os.fstat(self._file.fileno())
        if stat.st_size != catalog.source["file_size"]:
            self._file.close()
            raise ValueError("source file byte size differs from pinned GGUF")
        hasher = hashlib.sha256()
        while chunk := self._file.read(hash_block_bytes):
            hasher.update(chunk)
        actual_hash = hasher.hexdigest()
        after_hash = os.fstat(self._file.fileno())
        if (after_hash.st_dev, after_hash.st_ino, after_hash.st_size, after_hash.st_mtime_ns) != (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
        ):
            self._file.close()
            raise ValueError("source GGUF changed while its pinned identity was being verified")
        if actual_hash != catalog.source["sha256"]:
            self._file.close()
            raise ValueError("source file SHA256 differs from pinned GGUF")
        self._file.seek(0)
        self.source_sha256 = actual_hash
        self._stat_identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)

    def read_range(self, name: str, relative_offset: int, length: int) -> bytes:
        view = self.catalog.get(name)
        if (
            not isinstance(relative_offset, int)
            or not isinstance(length, int)
            or relative_offset < 0
            or length <= 0
            or relative_offset > view.byte_size
            or length > view.byte_size - relative_offset
        ):
            raise ValueError("requested byte range is outside the validated tensor view")
        self.verify_identity()
        self._file.seek(view.offset + relative_offset)
        data = self._file.read(length)
        if len(data) != length:
            raise ValueError("source tensor range is truncated")
        self.catalog.payloads_read = True
        return data

    def fileno(self) -> int:
        """Return the open descriptor whose source hash and stat identity were verified."""
        return self._file.fileno()

    def verify_identity(self) -> os.stat_result:
        """Recheck descriptor identity captured during full-source hashing."""
        stat = os.fstat(self._file.fileno())
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != self._stat_identity:
            raise ValueError("verified GGUF source changed after identity check")
        return stat

    def iter_chunks(self, name: str, chunk_bytes: int = 1 << 20) -> Iterator[bytes]:
        view = self.catalog.get(name)
        if not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
            raise ValueError("chunk size must be a positive integer")
        offset = 0
        while offset < view.byte_size:
            length = min(chunk_bytes, view.byte_size - offset)
            yield self.read_range(name, offset, length)
            offset += length

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "inventory", "sidecar", "role_map", "out"):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    args = parser.parse_args()
    catalog = InklingTensorCatalog.from_evidence(
        *(
            json.loads(path.read_text())
            for path in (args.manifest, args.inventory, args.sidecar, args.role_map)
        )
    )
    args.out.write_text(json.dumps(catalog.summary(), indent=2) + "\n")
    print(f"PASS: {len(catalog)} pinned tensor views validated; no payload was read")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
