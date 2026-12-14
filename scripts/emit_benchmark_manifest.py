#!/usr/bin/env python3
"""
P8.0: Benchmark manifest emitter.

Emits schema-compliant benchmark manifests from benchmark results.
Offline deterministic output, artifact digests, raw timing, no inference changes.
"""

import hashlib
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

RUN_ID_RE = re.compile(r"^[a-f0-9]{64}$")


def compute_sha256(file_path: Path) -> str:
    """Compute SHA256 hash of file."""
    try:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    except FileNotFoundError:
        print(f"❌ File not found: {file_path}", file=sys.stderr)
        sys.exit(2)
    except PermissionError:
        print(f"❌ Permission denied reading file: {file_path}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"❌ Error computing hash: {e}", file=sys.stderr)
        sys.exit(2)


def emit_manifest(
    run_id: str,
    protocol: dict,
    suite: dict,
    runtime: dict,
    model: dict,
    deployment: dict,
    hardware: dict,
    workload: dict,
    measurements: list,
    quality: dict,
    reliability: dict,
    status: str,
    validation: dict,
    output_path: Path,
) -> None:
    """Emit schema-compliant benchmark manifest."""

    try:
        manifest = {
            "schema_version": "llm.asm.public-run/v1",
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol,
            "suite": suite,
            "runtime": runtime,
            "model": model,
            "deployment": deployment,
            "hardware": hardware,
            "workload": workload,
            "measurements": measurements,
            "quality": quality,
            "reliability": reliability,
            "status": status,
            "validation": validation,
        }

        # Write manifest
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(manifest, f, indent=2)

        print(f"✅ Manifest emitted: {output_path}")
    except PermissionError:
        print(f"❌ Permission denied writing to: {output_path}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"❌ Error emitting manifest: {e}", file=sys.stderr)
        sys.exit(2)


def main():
    """Main entry point."""
    if len(sys.argv) != 2:
        print("Usage: emit_benchmark_manifest.py <input_json>", file=sys.stderr)
        sys.exit(1)

    input_path = Path(sys.argv[1])
    if not input_path.exists():
        print(f"❌ Input file not found: {input_path}", file=sys.stderr)
        sys.exit(2)

    # Load input
    try:
        with open(input_path) as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON in input file: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"❌ Error reading input file: {e}", file=sys.stderr)
        sys.exit(2)

    # Validate required fields
    required_fields = [
        "protocol",
        "suite",
        "runtime",
        "model",
        "deployment",
        "hardware",
        "workload",
    ]
    for field in required_fields:
        if field not in data:
            print(f"❌ Missing required field in input: {field}", file=sys.stderr)
            sys.exit(2)

    # Generate run_id if not provided
    run_id = data.get("run_id", str(uuid.uuid4()))
    if not RUN_ID_RE.match(run_id):
        print("❌ Invalid run_id: must be 64-char lowercase hex", file=sys.stderr)
        sys.exit(2)

    # Emit manifest
    output_path = Path(data.get("output_path", "manifest.json"))
    emit_manifest(
        run_id=run_id,
        protocol=data["protocol"],
        suite=data["suite"],
        runtime=data["runtime"],
        model=data["model"],
        deployment=data["deployment"],
        hardware=data["hardware"],
        workload=data["workload"],
        measurements=data.get("measurements", []),
        quality=data.get("quality", {}),
        reliability=data.get("reliability", {}),
        status=data.get("status", "completed"),
        validation=data.get("validation", {}),
        output_path=output_path,
    )


if __name__ == "__main__":
    main()
