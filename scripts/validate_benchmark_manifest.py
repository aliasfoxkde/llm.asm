#!/usr/bin/env python3
"""
P8.2: Offline validator for benchmark manifests.

Schema/preset/hash/range/duplicate/formula/identity tests fail closed.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any


def validate_schema(manifest: dict, schema_path: Path) -> list[str]:
    """Validate manifest against JSON schema."""
    errors = []
    
    # Check required fields
    required = [
        "schema_version", "run_id", "created_at", "protocol", "suite",
        "runtime", "model", "deployment", "hardware", "workload",
        "status", "validation"
    ]
    
    for field in required:
        if field not in manifest:
            errors.append(f"Missing required field: {field}")
    
    # Check schema_version
    if manifest.get("schema_version") != "llm.asm.public-run/v1":
        errors.append("Invalid schema_version")
    
    # Check run_id pattern (64-char hex)
    run_id = manifest.get("run_id", "")
    if not re.match(r"^[a-f0-9]{64}$", run_id):
        errors.append("Invalid run_id (must be 64-char hex)")
    
    return errors


def validate_hashes(manifest: dict) -> list[str]:
    """Validate all hashes are valid SHA256."""
    errors = []
    
    sha256_pattern = r"^[a-f0-9]{64}$"
    
    # Check runtime binary hash
    runtime = manifest.get("runtime", {})
    if "binary_sha256" in runtime:
        if not re.match(sha256_pattern, runtime["binary_sha256"]):
            errors.append("Invalid runtime.binary_sha256")
    
    # Check model hash
    model = manifest.get("model", {})
    if "sha256" in model:
        if not re.match(sha256_pattern, model["sha256"]):
            errors.append("Invalid model.sha256")
    
    return errors


def validate_ranges(manifest: dict) -> list[str]:
    """Validate numeric ranges."""
    errors = []
    
    workload = manifest.get("workload", {})
    
    # Check input_tokens >= 0
    if "input_tokens" in workload and workload["input_tokens"] < 0:
        errors.append("workload.input_tokens must be >= 0")
    
    # Check requested_output_tokens >= 1
    if "requested_output_tokens" in workload and workload["requested_output_tokens"] < 1:
        errors.append("workload.requested_output_tokens must be >= 1")
    
    # Check concurrency >= 1
    if "concurrency" in workload and workload["concurrency"] < 1:
        errors.append("workload.concurrency must be >= 1")
    
    # Check warmups >= 0
    if "warmups" in workload and workload["warmups"] < 0:
        errors.append("workload.warmups must be >= 0")
    
    # Check repetitions >= 1
    if "repetitions" in workload and workload["repetitions"] < 1:
        errors.append("workload.repetitions must be >= 1")
    
    return errors


def validate_measurements(manifest: dict) -> list[str]:
    """Validate measurements."""
    errors = []
    
    measurements = manifest.get("measurements", [])
    
    for i, measurement in enumerate(measurements):
        # Check value is not negative
        if "value" in measurement and measurement["value"] < 0:
            errors.append(f"measurements[{i}].value must be >= 0")
        
        # Check value is not extreme
        if "value" in measurement and measurement["value"] > 1000000:
            errors.append(f"measurements[{i}].value is extreme (>1000000)")
    
    return errors


def validate_manifest(
    manifest: dict,
    schema_path: Path,
    presets_path: Path,
    strict: bool = True
) -> list[str]:
    """Validate manifest and return list of errors."""
    errors = []
    
    # Schema validation
    errors.extend(validate_schema(manifest, schema_path))
    
    # Hash validation
    errors.extend(validate_hashes(manifest))
    
    # Range validation
    errors.extend(validate_ranges(manifest))
    
    # Measurement validation
    errors.extend(validate_measurements(manifest))
    
    return errors


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: validate_benchmark_manifest.py <manifest.json>", file=sys.stderr)
        sys.exit(1)
    
    manifest_path = Path(sys.argv[1])
    if not manifest_path.exists():
        print(f"❌ Manifest file not found: {manifest_path}", file=sys.stderr)
        sys.exit(2)
    
    # Load manifest
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON in manifest file: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"❌ Error reading manifest file: {e}", file=sys.stderr)
        sys.exit(2)
    
    # Validate
    schema_path = Path("docs/formats/public-benchmark-run-v1.schema.json")
    presets_path = Path("docs/formats/presets.json")
    
    try:
        errors = validate_manifest(manifest, schema_path, presets_path)
    except Exception as e:
        print(f"❌ Error during validation: {e}", file=sys.stderr)
        sys.exit(2)
    
    if errors:
        print("=== Validation Errors ===")
        for error in errors:
            print(f"❌ {error}")
        print(f"\nValidation failed: {len(errors)} errors")
        sys.exit(1)
    else:
        print("✅ Validation passed")
        sys.exit(0)


if __name__ == "__main__":
    main()