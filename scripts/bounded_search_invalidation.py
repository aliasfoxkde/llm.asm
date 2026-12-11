#!/usr/bin/env python3
"""Compare explicit dependency snapshots for selective search reuse."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "llm.asm.bounded-search-dependencies-v1"
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
COMMIT_RE = re.compile(r"[0-9a-f]{7,40}\Z")
DIMENSIONS = (
    "model_quantization_sha256",
    "adapter_sha256",
    "table_sha256",
    "tokenizer_template_sha256",
    "runtime_binary_sha256",
    "source_commit",
    "cpu_topology_sha256",
    "gpu_identity_sha256",
    "gpu_topology_sha256",
    "driver_sha256",
    "cuda_runtime_sha256",
    "memory_policy_sha256",
)

# Each test declares only the inputs that can change its measurements or validity.
TEST_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "cpu_model_inference": (
        "model_quantization_sha256",
        "adapter_sha256",
        "tokenizer_template_sha256",
        "runtime_binary_sha256",
        "source_commit",
        "cpu_topology_sha256",
        "memory_policy_sha256",
    ),
    "gpu_model_inference": (
        "model_quantization_sha256",
        "adapter_sha256",
        "tokenizer_template_sha256",
        "runtime_binary_sha256",
        "source_commit",
        "gpu_identity_sha256",
        "gpu_topology_sha256",
        "driver_sha256",
        "cuda_runtime_sha256",
        "memory_policy_sha256",
    ),
    "cpu_table_lookup": (
        "table_sha256",
        "runtime_binary_sha256",
        "source_commit",
        "cpu_topology_sha256",
        "memory_policy_sha256",
    ),
    "gpu_table_lookup": (
        "table_sha256",
        "runtime_binary_sha256",
        "source_commit",
        "gpu_identity_sha256",
        "gpu_topology_sha256",
        "driver_sha256",
        "cuda_runtime_sha256",
        "memory_policy_sha256",
    ),
}


class DependencySnapshotError(ValueError):
    """Raised for malformed dependency snapshots."""


def load_snapshot(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DependencySnapshotError(f"snapshot_json_invalid:{path}") from exc
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise DependencySnapshotError("dependency_snapshot_schema_invalid")
    dimensions = value.get("dimensions")
    if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
        raise DependencySnapshotError("dependency_snapshot_dimensions_invalid")
    _validate_dimensions(dimensions)
    return value


def _validate_dimensions(dimensions: dict[str, Any]) -> None:
    for key, item in dimensions.items():
        if item is None:
            continue
        if not isinstance(item, str):
            raise DependencySnapshotError("dependency_snapshot_value_invalid")
        pattern = COMMIT_RE if key == "source_commit" else SHA256_RE
        if not pattern.fullmatch(item):
            raise DependencySnapshotError("dependency_snapshot_value_invalid")


def compare_snapshots(
    previous: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    """Return exactly which test records need new measurements."""
    for snapshot in (previous, current):
        if snapshot.get("schema") != SCHEMA:
            raise DependencySnapshotError("dependency_snapshot_schema_invalid")
        dimensions = snapshot.get("dimensions")
        if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
            raise DependencySnapshotError("dependency_snapshot_dimensions_invalid")
        _validate_dimensions(dimensions)

    old = previous["dimensions"]
    new = current["dimensions"]
    changed = [key for key in DIMENSIONS if old[key] != new[key]]
    rerun: dict[str, dict[str, Any]] = {}
    reusable: list[str] = []
    for test_id, dependencies in TEST_DEPENDENCIES.items():
        unknown = [key for key in dependencies if old[key] is None or new[key] is None]
        relevant_changes = [key for key in changed if key in dependencies]
        reasons = sorted(set(unknown + relevant_changes))
        if reasons:
            rerun[test_id] = {
                "changed_or_unknown_dependencies": reasons,
                "reason": "dependency_unknown" if unknown else "dependency_changed",
            }
        else:
            reusable.append(test_id)
    return {
        "schema": "llm.asm.bounded-search-invalidation-result-v1",
        "changed_dimensions": changed,
        "rerun": rerun,
        "reusable": reusable,
        "policy": "only tests declaring changed dependencies are invalidated; unknown required dependencies fail closed",
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = compare_snapshots(
            load_snapshot(args.previous), load_snapshot(args.current)
        )
    except DependencySnapshotError as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}, sort_keys=True))
        return 2
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        sys.stdout.write(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
