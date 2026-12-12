#!/usr/bin/env python3
"""
P8.1: Privacy sanitizer for benchmark exports.

Allowlist and redaction for host/user/serial/path/IP/token/prompt/response.
Redact by default, explicit opt-in required.
"""

import json
import sys
from pathlib import Path
from typing import Any, Optional


# Default allowlist: safe to export
DEFAULT_ALLOWLIST = {
    "schema_version",
    "run_id",
    "created_at",
    "protocol.id",
    "protocol.version",
    "suite.id",
    "suite.version",
    "suite.scenario",
    "runtime.name",
    "runtime.version",
    "runtime.commit",
    "model.id",
    "model.revision",
    "model.quantization",
    "deployment.mode",
    "deployment.backend",
    "deployment.locality",
    "hardware.cpu.vendor",
    "hardware.cpu.model",
    "hardware.cpu.isa",
    "hardware.memory_gib",
    "workload.input_tokens",
    "workload.requested_output_tokens",
    "workload.concurrency",
    "workload.warmups",
    "workload.repetitions",
    "measurements",
    "quality.gate_result",
    "status"
}


def get_nested_value(data: dict, path: str) -> Any:
    """Get nested value from dict using dot notation."""
    keys = path.split(".")
    value = data
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return None
    return value


def set_nested_value(data: dict, path: str, value: Any) -> None:
    """Set nested value in dict using dot notation."""
    keys = path.split(".")
    current = data
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def sanitize_manifest(
    manifest: dict,
    allowlist: Optional[set[str]] = None,
    redact_prompt: bool = True,
    redact_response: bool = True,
    redact_paths: bool = True,
    redact_network: bool = True,
    redact_user: bool = True
) -> dict:
    """Sanitize manifest for export."""
    
    if allowlist is None:
        allowlist = DEFAULT_ALLOWLIST
    
    # Create sanitized copy
    sanitized: dict[str, Any] = {}
    
    # Export allowlisted fields
    for field in allowlist:
        value = get_nested_value(manifest, field)
        if value is not None:
            set_nested_value(sanitized, field, value)
    
    # Redact sensitive fields
    if redact_prompt:
        # Redact prompt text
        if "workload" in sanitized and "prompt" in sanitized["workload"]:
            sanitized["workload"]["prompt"] = "[REDACTED]"
    
    if redact_response:
        # Redact response text
        if "measurements" in sanitized:
            for measurement in sanitized["measurements"]:
                if "response" in measurement:
                    measurement["response"] = "[REDACTED]"
    
    if redact_paths:
        # Redact absolute paths
        if "deployment" in sanitized:
            for key in ["os", "kernel", "image_digest"]:
                if key in sanitized["deployment"]:
                    sanitized["deployment"][key] = "[REDACTED]"
    
    if redact_network:
        # Redact network identifiers
        if "hardware" in sanitized:
            if "gpus" in sanitized["hardware"]:
                for gpu in sanitized["hardware"]["gpus"]:
                    if "serial" in gpu:
                        gpu["serial"] = "[REDACTED]"
    
    if redact_user:
        # Redact user identifiers
        for key in ["contributor", "notes"]:
            if key in sanitized:
                sanitized[key] = "[REDACTED]"
    
    return sanitized


def preview_export(manifest: dict, allowlist: Optional[set[str]] = None) -> dict:
    """Preview what will be exported."""
    
    if allowlist is None:
        allowlist = DEFAULT_ALLOWLIST
    
    preview: dict[str, Any] = {
        "exported_fields": [],
        "redacted_fields": []
    }
    
    # Find exported fields
    for field in allowlist:
        value = get_nested_value(manifest, field)
        if value is not None:
            preview["exported_fields"].append(field)
    
    # Find redacted fields
    all_fields = set()
    def collect_fields(data: dict, prefix: str = ""):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else key
            all_fields.add(path)
            if isinstance(value, dict):
                collect_fields(value, path)
    
    collect_fields(manifest)
    
    for field in all_fields:
        if field not in allowlist:
            preview["redacted_fields"].append(field)
    
    return preview


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: sanitize_benchmark_export.py <input_manifest.json> [output_manifest.json]", file=sys.stderr)
        sys.exit(1)
    
    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    
    if not input_path.exists():
        print(f"❌ Input file not found: {input_path}", file=sys.stderr)
        sys.exit(2)
    
    # Load manifest
    try:
        with open(input_path) as f:
            manifest = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON in input file: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"❌ Error reading input file: {e}", file=sys.stderr)
        sys.exit(2)
    
    # Preview export
    preview = preview_export(manifest)
    print("=== Export Preview ===")
    print(f"Exported fields: {len(preview['exported_fields'])}")
    print(f"Redacted fields: {len(preview['redacted_fields'])}")
    print()
    
    # Sanitize
    sanitized = sanitize_manifest(manifest)
    
    # Output
    if output_path:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(sanitized, f, indent=2)
            print(f"✅ Sanitized manifest written: {output_path}")
        except PermissionError:
            print(f"❌ Permission denied writing to: {output_path}", file=sys.stderr)
            sys.exit(2)
        except Exception as e:
            print(f"❌ Error writing output file: {e}", file=sys.stderr)
            sys.exit(2)
    else:
        print(json.dumps(sanitized, indent=2))


if __name__ == "__main__":
    main()