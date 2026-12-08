#!/usr/bin/env python3
"""Read, validate, and dump versioned runtime configurations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from capability_filter import check_candidate
from migrate_runtime_config import validate_runtime_config


BACKENDS = {
    "cpu": ("cpu", None, None),
    "cuda-sm80": ("cuda", "8.0", "p0_10_rtx_runtime"),
    "cuda-volta": ("cuda-volta-qwen3", "7.0", "p0_7_gpu1_bounded"),
}
def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path}: root must be a JSON object")
    return value


def canonical_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_errors(hardware_doc: dict[str, Any], model_doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    hardware = hardware_doc.get("hardware")
    system = hardware_doc.get("system")
    environment = hardware_doc.get("execution_environment")
    fingerprints = hardware_doc.get("fingerprints")
    if hardware_doc.get("schema") != "llm.asm.hardware-fingerprint" or hardware_doc.get("version") != 1:
        errors.append("hardware_fingerprint_format_or_version_invalid")
    if not isinstance(hardware, dict) or not isinstance(system, dict) or not isinstance(environment, dict) or not isinstance(fingerprints, dict):
        errors.append("hardware_fingerprint_missing_required_objects")
    else:
        if not isinstance(hardware.get("cpu"), dict) or not isinstance(hardware.get("gpus"), list) or not isinstance(hardware.get("memory_bytes"), int):
            errors.append("hardware_fingerprint_inventory_incomplete")
        if not isinstance(system.get("os"), str) or not isinstance(system.get("kernel"), str):
            errors.append("hardware_fingerprint_system_software_missing")
        if not isinstance(environment.get("backends"), list):
            errors.append("hardware_fingerprint_backend_inventory_missing")
        hardware_hash = canonical_digest(hardware)
        if fingerprints.get("hardware_sha256") != hardware_hash:
            errors.append("hardware_fingerprint_digest_mismatch")
        environment_projection = {
            "hardware_sha256": hardware_hash,
            "system_software": {"os": system.get("os"), "kernel": system.get("kernel")},
            "execution_environment": environment,
        }
        if fingerprints.get("environment_sha256") != canonical_digest(environment_projection):
            errors.append("environment_fingerprint_digest_mismatch")
    model = model_doc.get("model")
    contract = model_doc.get("runtime_contract")
    model_fingerprints = model_doc.get("fingerprints")
    if model_doc.get("format") != "llm-asm-model-fingerprint-v1" or not isinstance(model, dict) or not isinstance(contract, dict) or not isinstance(model_fingerprints, dict):
        errors.append("model_fingerprint_format_or_objects_invalid")
    else:
        model_hash = canonical_digest(model)
        if model_fingerprints.get("model_sha256") != model_hash:
            errors.append("model_fingerprint_digest_mismatch")
        contract_hash = canonical_digest({"model_sha256": model_hash, "runtime_contract": contract})
        if model_fingerprints.get("runtime_contract_sha256") != contract_hash:
            errors.append("model_runtime_contract_digest_mismatch")
    return errors


def validate_config(
    config: dict[str, Any],
    hardware_doc: dict[str, Any],
    model_doc: dict[str, Any],
    physical_gates: dict[str, bool],
    verified_model_sha256: str | None,
    visible_gpu_uuids: list[str] | None,
) -> dict[str, Any]:
    syntax_errors = validate_runtime_config(config)
    if syntax_errors:
        unsupported = [error.split(":", 1)[0] for error in syntax_errors if error.endswith(":unsupported_option")]
        return {"status": "invalid", "schema_version": config.get("schema_version"), "unsupported_options": unsupported, "rejection_reasons": syntax_errors}

    input_errors = fingerprint_errors(hardware_doc, model_doc)
    if input_errors:
        return {"status": "invalid", "schema_version": config["schema_version"], "unsupported_options": [], "rejection_reasons": input_errors}
    hardware = hardware_doc.get("hardware", {})
    environment = hardware_doc.get("execution_environment", {})
    model = model_doc.get("model", {})
    expected_hash = config["model"]["sha256"]
    model_hashes = {item.get("sha256") for item in model.get("weights", []) if isinstance(item, dict)}
    errors: list[str] = []
    if verified_model_sha256 is None:
        errors.append("model_file_not_found_or_unreadable")
    elif verified_model_sha256 != expected_hash:
        errors.append("model_file_sha256_mismatch")
    if expected_hash not in model_hashes:
        errors.append("model_sha256_does_not_match_fingerprint")
    architecture = model.get("architecture") or {}
    if architecture.get("name") != "qwen3":
        errors.append("model_architecture_not_supported_by_current_runtime")
    quantizations = {item.get("quantization") for item in model.get("weights", []) if isinstance(item, dict)}
    if "Q8_0" not in quantizations:
        errors.append("model_quantization_not_supported_by_current_runtime")
    if architecture.get("context_limit_tokens") is not None and config["runtime"]["context_tokens"] > architecture["context_limit_tokens"]:
        errors.append("context_exceeds_model_limit")

    backend = config["selection"]["backend"]
    engine_backend, minimum_cc, safety_gate = BACKENDS[backend]
    backends = environment.get("backends", [])
    backend_record = next((item for item in backends if item.get("name") == engine_backend), None)
    if backend_record is None or backend_record.get("status") != "tested":
        errors.append(f"backend_not_validated:{engine_backend}")

    requirements: dict[str, Any] = {"model_architecture": "qwen3"}
    if minimum_cc is not None:
        if visible_gpu_uuids != [config["selection"]["device_uuid"]]:
            errors.append("cuda_visible_devices_must_contain_only_selected_uuid")
        requirements["min_gpu_compute_capability"] = minimum_cc
        requirements["gpu_uuid"] = config["selection"]["device_uuid"]
        requirements["physical_safety_gate"] = safety_gate
    errors.extend(check_candidate(
        {"requirements": requirements}, hardware, environment, model, physical_gates
    ))

    gpus = [
        {"uuid": gpu.get("uuid"), "name": gpu.get("name"), "compute_capability": gpu.get("compute_capability"), "vram_bytes": gpu.get("vram_bytes")}
        for gpu in hardware.get("gpus", [])
    ]
    return {
        "status": "eligible" if not errors else "ineligible",
        "schema_version": config["schema_version"],
        "host": hardware_doc.get("system", {}).get("host_alias"),
        "hardware_snapshot_generated_at_utc": hardware_doc.get("generated_at_utc"),
        "hardware_sha256": hardware_doc.get("fingerprints", {}).get("hardware_sha256"),
        "model_sha256": expected_hash,
        "model_file_verified": verified_model_sha256 == expected_hash,
        "selected_backend": backend,
        "selected_device_uuid": config["selection"]["device_uuid"],
        "visible_gpu_uuids": visible_gpu_uuids,
        "selected_profile": None,
        "detected_capabilities": {"cpu_isa": hardware.get("cpu", {}).get("runtime_isa", []), "memory_bytes": hardware.get("memory_bytes"), "gpus": gpus},
        "unsupported_options": [],
        "rejection_reasons": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dump = commands.add_parser("dump", help="read and print a v1 config as normalized JSON")
    dump.add_argument("--config", required=True, type=Path)
    validate = commands.add_parser("validate", help="check schema shape and capability eligibility")
    validate.add_argument("--config", required=True, type=Path)
    validate.add_argument("--hardware", required=True, type=Path)
    validate.add_argument("--model-fingerprint", required=True, type=Path)
    validate.add_argument("--physical-gates", type=Path, help="JSON object mapping named safety gates to booleans")
    args = parser.parse_args(argv)
    try:
        config = read_json(args.config)
        syntax_errors = validate_runtime_config(config)
        if args.command == "dump":
            unsupported = [error.split(":", 1)[0] for error in syntax_errors if error.endswith(":unsupported_option")]
            result = {"schema_version": config.get("schema_version"), "valid": not syntax_errors, "unsupported_options": unsupported, "errors": syntax_errors, "config": config}
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if not syntax_errors else 2
        hardware = read_json(args.hardware)
        model = read_json(args.model_fingerprint)
        gates = read_json(args.physical_gates) if args.physical_gates else {}
        if any(not isinstance(value, bool) for value in gates.values()):
            raise ValueError("physical gate values must be booleans")
        model_path = Path(config.get("model", {}).get("path", ""))
        if not model_path.is_absolute():
            model_path = Path.cwd() / model_path
        verified_hash = file_sha256(model_path) if model_path.is_file() else None
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        visible_uuids = None if visible is None else [item for item in visible.split(",") if item]
        result = validate_config(config, hardware, model, gates, verified_hash, visible_uuids)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"status": "invalid", "errors": [str(exc)]}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "eligible" else 2


if __name__ == "__main__":
    raise SystemExit(main())
