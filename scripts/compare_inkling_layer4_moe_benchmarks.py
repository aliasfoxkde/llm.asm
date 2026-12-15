#!/usr/bin/env python3
"""Check identity, run policy and numerical parity across P1.437 hosts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EXACT_FIELDS = (
    ("model", "sha256"),
    ("model", "source_revision"),
    ("source", "commit"),
    ("source", "native_binary_sha256"),
    ("source", "bundle_sha256"),
    ("source", "capture_sha256"),
    ("source", "gate_input_sha256"),
    ("source", "gate_weights_sha256"),
    ("source", "down_weights_sha256"),
    ("source", "build_flags"),
    ("execution", "backend"),
    ("execution", "affinity"),
    ("execution", "worker_threads"),
    ("execution", "openmp_openblas_mkl_threads"),
    ("execution", "cuda_visible_devices"),
    ("execution", "warmups"),
    ("execution", "repetitions"),
    ("execution", "tokens_per_iteration"),
    ("execution", "routes_per_iteration"),
    ("execution", "unique_expert_slices"),
)


def read(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)  # type: ignore[no-any-return]


def field(data: dict, group: str, name: str):
    return data[group][name]


def compare(local_path: Path, remote_path: Path) -> dict:
    local = read(local_path)
    remote = read(remote_path)
    for group, name in EXACT_FIELDS:
        if field(local, group, name) != field(remote, group, name):
            raise ValueError(f"host manifests differ at {group}.{name}")
    if (
        local["source"]["dirty_tree_at_measurement"]
        != remote["source"]["dirty_tree_at_measurement"]
    ):
        raise ValueError("host manifests disagree on source-tree cleanliness")
    if local["execution"]["worker_threads"] != 1 or remote["execution"]["worker_threads"] != 1:
        raise ValueError("benchmark did not execute with exactly one worker")
    if (
        local["execution"]["cuda_visible_devices"] != "empty"
        or remote["execution"]["cuda_visible_devices"] != "empty"
    ):
        raise ValueError("GPU visibility was not disabled for CPU baseline")
    for host, result in (("local", local), ("T5500", remote)):
        errors = result.get("parity_max_abs", {})
        if set(errors) != {"gate_up", "situ", "down", "weighted", "output"}:
            raise ValueError(f"{host} parity stage inventory differs")
        if any(
            not isinstance(error, (int, float)) or error < 0 or error > 1e-3
            for error in errors.values()
        ):
            raise ValueError(f"{host} numerical parity exceeded 1e-3")
        if (
            result["throughput"]["routes_per_second"] <= 0
            or result["throughput"]["graph_positions_per_second"] <= 0
        ):
            raise ValueError(f"{host} throughput is not positive")
    return {
        "result": "PASS matched P1.437 CPU benchmark inputs and parity gates",
        "exact_manifest_fields": [f"{group}.{name}" for group, name in EXACT_FIELDS],
        "parity_tolerance": 1e-3,
        "local_max_abs": max(local["parity_max_abs"].values()),
        "t5500_max_abs": max(remote["parity_max_abs"].values()),
        "throughput_is_host_specific": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("t5500", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = compare(args.local, args.t5500)
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
