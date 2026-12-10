#!/usr/bin/env python3
"""
End-to-end benchmark workflow orchestrator.

Runs the complete benchmark pipeline:
1. Emit manifest from benchmark results
2. Validate manifest
3. Sanitize for export
4. Generate dataset
"""

import sys
from pathlib import Path

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).parent))

from emit_benchmark_manifest import emit_manifest
from validate_benchmark_manifest import validate_manifest
from sanitize_benchmark_export import sanitize_manifest
from generate_benchmark_dataset import generate_dataset


def run_workflow(
    input_json: Path,
    output_dir: Path,
    dataset_dir: Path,
    strict_validation: bool = True
) -> dict:
    """Run complete benchmark workflow."""
    
    print("=== Benchmark Workflow ===\n")
    
    # Step 1: Emit manifest
    print("Step 1: Emitting manifest...")
    manifest_path = output_dir / "manifest.json"
    
    import json
    with open(input_json) as f:
        data = json.load(f)
    
    emit_manifest(
        run_id=data.get("run_id", ""),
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
        output_path=manifest_path
    )
    print()
    
    # Step 2: Validate manifest
    print("Step 2: Validating manifest...")
    schema_path = Path("docs/formats/public-benchmark-run-v1.schema.json")
    presets_path = Path("docs/formats/presets.json")
    
    with open(manifest_path) as f:
        manifest = json.load(f)
    
    errors = validate_manifest(manifest, schema_path, presets_path, strict=strict_validation)
    
    if errors:
        print("❌ Validation failed:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)
    
    print("✅ Validation passed")
    print()
    
    # Step 3: Sanitize for export
    print("Step 3: Sanitizing for export...")
    sanitized_path = output_dir / "manifest-sanitized.json"
    sanitized = sanitize_manifest(manifest)
    
    with open(sanitized_path, "w") as f:
        json.dump(sanitized, f, indent=2)
    
    print(f"✅ Sanitized manifest written: {sanitized_path}")
    print()
    
    # Step 4: Generate dataset
    print("Step 4: Generating dataset...")
    dataset = generate_dataset(output_dir, dataset_dir)
    print()
    
    print("=== Workflow Complete ===")
    
    return {
        "manifest_path": str(manifest_path),
        "sanitized_path": str(sanitized_path),
        "dataset": dataset
    }


def main():
    """Main entry point."""
    if len(sys.argv) < 4:
        print("Usage: run_benchmark_workflow.py <input.json> <output_dir> <dataset_dir>", file=sys.stderr)
        sys.exit(1)
    
    input_json = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    dataset_dir = Path(sys.argv[3])
    
    if not input_json.exists():
        print(f"❌ Input file not found: {input_json}", file=sys.stderr)
        sys.exit(2)
    
    try:
        run_workflow(input_json, output_dir, dataset_dir)
    except Exception as e:
        print(f"❌ Workflow failed: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()