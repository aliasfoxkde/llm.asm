#!/usr/bin/env python3
"""Decode all tensors in the pinned IQ3_S GGUF and compare prior oracle hashes."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

from gguf_q2_to_asmbin import GGML_Q2_0, GGUF
from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads
from verify_inkling_gguf_inventory import validate_inventory


HASH_FIELDS = (
    "reader_decoded_f32_sha256",
    "reader_f32_sha256",
    "decoded_f32_sha256",
    "direct_f32_sha256",
    "direct_expansion_f32_sha256",
)
IQ3S_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"


def collect_expected_hashes(inventory: dict, evidence_dir: Path) -> dict[str, str]:
    names = {item["name"] for item in inventory["tensors"]}
    found: dict[str, set[str]] = {}

    def walk(value, scope=""):
        if isinstance(value, dict):
            artifact = value.get("artifact")
            if isinstance(artifact, str):
                scope = artifact
            elif isinstance(artifact, dict):
                scope = artifact.get("file", scope)
            file_name = value.get("file")
            if isinstance(file_name, str) and file_name.endswith(".gguf"):
                scope = file_name
            if value.get("name") in names and IQ3S_FILE in scope:
                for field in HASH_FIELDS:
                    digest = value.get(field)
                    if isinstance(digest, str) and len(digest) == 64:
                        found.setdefault(value["name"], set()).add(digest)
            for child in value.values():
                walk(child, scope)
        elif isinstance(value, list):
            for child in value:
                walk(child, scope)

    for path in evidence_dir.glob("*.json"):
        try:
            walk(json.loads(path.read_text()), path.name)
        except (OSError, json.JSONDecodeError):
            continue
    # P1.34 Q8_0 and P1.121 Q2_0 evidence are identity-bound through exact names,
    # shapes, offsets, sizes and the coverage audit rather than an artifact field.
    q8 = json.loads((evidence_dir / "2026-12-04-p1-34-all-q8-c-parity.json").read_text())
    q2 = json.loads((evidence_dir / "2026-12-05-p1-121-q2-0-iq3s-reader-parity.json").read_text())
    source_by_name = {item["name"]: item for item in inventory["tensors"]}
    for doc in (q8, q2):
        for item in doc["tensors"]:
            source = source_by_name.get(item["name"])
            if source is None:
                continue
            if (
                tuple(source["shape"]) != tuple(item["shape"])
                or source["offset"] != item["offset"]
                or source["byte_size"] != item["payload_bytes"]
            ):
                raise ValueError(
                    f"oracle evidence metadata differs from IQ3_S source inventory: {item['name']}"
                )
            digest = item.get("decoded_f32_sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"oracle decoded hash missing for {item['name']}")
            found.setdefault(item["name"], set()).add(digest)
    missing = names - found.keys()
    conflicts = {name: hashes for name, hashes in found.items() if len(hashes) != 1}
    if missing or conflicts:
        raise ValueError(
            f"per-tensor oracle hash coverage incomplete: missing={len(missing)}, conflicts={len(conflicts)}"
        )
    return {name: next(iter(hashes)) for name, hashes in found.items()}


def compare_hashes(expected: dict[str, str], observed: dict[str, str]) -> dict:
    if set(expected) != set(observed):
        raise ValueError("observed generic-reader tensor names differ from oracle coverage")
    mismatches = [name for name in expected if expected[name] != observed[name]]
    if mismatches:
        raise ValueError(
            f"generic-reader decoded F32 hashes differ from oracle for {len(mismatches)} tensors; first={mismatches[0]}"
        )
    return {
        "tensor_count": len(expected),
        "all_decoded_hashes_match_oracles": True,
        "mismatch_count": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--role-map", type=Path, required=True)
    parser.add_argument("--coverage-audit", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest, inventory = (
        json.loads(args.manifest.read_text()),
        json.loads(args.inventory.read_text()),
    )
    sidecar, role_map = json.loads(args.sidecar.read_text()), json.loads(args.role_map.read_text())
    coverage = json.loads(args.coverage_audit.read_text())
    source_validation = json.loads(args.source_validation.read_text())
    catalog = InklingTensorCatalog.from_evidence(manifest, inventory, sidecar, role_map)
    with VerifiedTensorPayloads(catalog, args.source):
        pass  # Full source SHA and size are reverified before tensor decoding.
    expected = collect_expected_hashes(inventory, args.inventory.parent)
    reader = GGUF(str(args.source))
    import os

    try:
        validate_inventory(
            inventory,
            reader.tensors,
            reader.version,
            os.fstat(reader.f.fileno()).st_size,
            source_validation,
            coverage,
        )
        observed = {}
        for index, item in enumerate(inventory["tensors"], 1):
            name = item["name"]
            if item["type_id"] == GGML_Q2_0:
                # P1.120/121 pin the upstream GGML QK2_0 block group as 64.
                reader.tensors[name]["q2_group"] = 64
            values = reader.read_f32(name)
            observed[name] = hashlib.sha256(values.astype("<f4", copy=False).tobytes()).hexdigest()
            del values
            if index % 16 == 0 or index == len(inventory["tensors"]):
                print(f"{index}/{len(inventory['tensors'])} {name} decoded", flush=True)
            gc.collect()
        summary = compare_hashes(expected, observed)
    finally:
        reader.f.close()
    result = {
        "schema": "llm.asm.inkling-gguf-reader-full-sweep",
        "schema_version": 1,
        "source_file": inventory["file"],
        "source_sha256_verified": source_validation["source_sha256_verified"],
        **summary,
        "decoded_f32_sha256_by_tensor": observed,
        "model_loaded": False,
        "inference_performed": False,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {summary['tensor_count']} generic-reader tensor hashes match independent oracle records"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
