#!/usr/bin/env python3
"""Compare local and T5500 P1.436 results with explicit numeric bounds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MAX_ERROR = 1e-3
IDENTITY_FIELDS = (
    "task",
    "result",
    "model_sha256",
    "source_revision",
    "capture_sha256",
    "gate_input_sha256",
    "gate_weight_export_sha256",
    "down_weight_export_sha256",
    "runtime_hashes",
    "route_count",
    "unique_expert_count",
    "upstream_tolerance",
    "complete_runtime_claim",
    "performance_claim",
)


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)  # type: ignore[no-any-return]


def compare(local_path: Path, remote_path: Path) -> dict:
    local = load(local_path)
    remote = load(remote_path)
    for field in IDENTITY_FIELDS:
        if local.get(field) != remote.get(field):
            raise ValueError(f"local and T5500 {field} differ")
    local_errors = local.get("intermediate_max_absolute_errors", {})
    remote_errors = remote.get("intermediate_max_absolute_errors", {})
    expected_stages = {
        "gate_up_max_abs",
        "situ_max_abs",
        "down_max_abs",
        "weighted_max_abs",
        "moe_output_max_abs",
    }
    if set(local_errors) != expected_stages or set(remote_errors) != expected_stages:
        raise ValueError("intermediate validation stage inventory differs")
    for label, errors in (("local", local_errors), ("T5500", remote_errors)):
        for stage, error in errors.items():
            if not isinstance(error, (float, int)) or error < 0 or error > MAX_ERROR:
                raise ValueError(f"{label} {stage} error exceeds {MAX_ERROR}")
    return {
        "result": "PASS local and T5500 P1.436 identity and bounded parity",
        "identity_fields_match": list(IDENTITY_FIELDS),
        "max_absolute_error": {
            "local": max(local_errors.values()),
            "t5500": max(remote_errors.values()),
        },
        "tolerance": MAX_ERROR,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("t5500", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.local, args.t5500), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
