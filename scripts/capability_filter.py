#!/usr/bin/env python3
"""Fail-closed capability checks for benchmark candidates."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def version_tuple(value: str) -> tuple[int, ...] | None:
    parts = re.findall(r"\d+", value)
    return tuple(map(int, parts)) if parts else None


def check_candidate(
    candidate: dict[str, Any],
    hardware: dict[str, Any],
    environment: dict[str, Any],
    model: dict[str, Any],
    physical_gates: dict[str, bool],
) -> list[str]:
    """Return stable, actionable rejection reasons; empty means eligible."""
    reasons: list[str] = []
    requirements = candidate.get("requirements", {})
    cpu = hardware.get("cpu", {})

    for feature in requirements.get("cpu_isa_all", []):
        if feature not in cpu.get("runtime_isa", []):
            reasons.append(f"cpu_isa_missing:{feature}")

    minimum_memory = requirements.get("min_host_memory_bytes")
    if minimum_memory is not None and hardware.get("memory_bytes", 0) < minimum_memory:
        reasons.append(f"host_memory_below_minimum:{minimum_memory}")

    minimum_cc = requirements.get("min_gpu_compute_capability")
    minimum_vram = requirements.get("min_gpu_vram_bytes")
    gpu_uuid = requirements.get("gpu_uuid")
    if minimum_cc is not None or minimum_vram is not None or gpu_uuid is not None:
        eligible_gpu = None
        for gpu in hardware.get("gpus", []):
            cc = version_tuple(str(gpu.get("compute_capability", "")))
            if gpu_uuid is not None and gpu.get("uuid") != gpu_uuid:
                continue
            if minimum_cc is not None and (cc is None or cc < version_tuple(str(minimum_cc))):  # type: ignore[operator]
                continue
            if minimum_vram is not None and gpu.get("vram_bytes", 0) < minimum_vram:
                continue
            eligible_gpu = gpu
            break
        if eligible_gpu is None:
            reasons.append("no_gpu_satisfies_compute_capability_vram_and_identity")

    minimum_driver = requirements.get("min_driver_version")
    if minimum_driver is not None:
        backend_name = requirements.get("driver_backend")
        backend = next(
            (item for item in environment.get("backends", []) if item.get("name") == backend_name),
            None,
        )
        actual = version_tuple(str(backend.get("driver_version", ""))) if backend else None
        required = version_tuple(str(minimum_driver))
        if actual is None or required is None or actual < required:
            reasons.append(f"driver_version_unavailable_or_below_minimum:{minimum_driver}")

    architecture = requirements.get("model_architecture")
    model_architecture = model.get("architecture") or {}
    if architecture is not None and model_architecture.get("name") != architecture:
        reasons.append(f"model_architecture_mismatch:{architecture}")
    minimum_layers = requirements.get("min_model_layers")
    actual_layers = model_architecture.get("layers")
    if minimum_layers is not None and (actual_layers is None or actual_layers < minimum_layers):
        reasons.append(f"model_layers_unknown_or_below_minimum:{minimum_layers}")

    required_gate = requirements.get("physical_safety_gate")
    if required_gate is not None and physical_gates.get(required_gate) is not True:
        reasons.append(f"physical_safety_gate_not_cleared:{required_gate}")
    return reasons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", required=True, type=Path, help="hardware fingerprint JSON")
    parser.add_argument(
        "--environment", required=True, type=Path, help="execution-environment fingerprint JSON"
    )
    parser.add_argument("--model", required=True, type=Path, help="model fingerprint JSON")
    parser.add_argument(
        "--plan", required=True, type=Path, help="JSON with candidates and physical_gates"
    )
    args = parser.parse_args()
    hardware_doc = json.loads(args.hardware.read_text())
    environment_doc = json.loads(args.environment.read_text())
    model_doc = json.loads(args.model.read_text())
    plan = json.loads(args.plan.read_text())
    results = []
    for candidate in plan.get("candidates", []):
        reasons = check_candidate(
            candidate,
            hardware_doc["hardware"],
            environment_doc["execution_environment"],
            model_doc["model"],
            plan.get("physical_gates", {}),
        )
        results.append(
            {"id": candidate.get("id"), "eligible": not reasons, "rejection_reasons": reasons}
        )
    print(json.dumps({"results": results}, indent=2))
    return 0 if all(item["eligible"] for item in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
