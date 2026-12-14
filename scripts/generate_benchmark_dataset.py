#!/usr/bin/env python3
"""
P8.3: Deterministic dataset generator.

Accepted records only, stable output, provenance links, duplicate handling.
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

RUN_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")


def generate_dataset(
    input_dir: Path,
    output_dir: Path,
    min_trust_label: str = "protocol-valid",
    version: str | None = None,
) -> dict:
    """Generate deterministic dataset from accepted records."""

    # Trust label hierarchy
    trust_hierarchy = {"submitted": 0, "protocol-valid": 1, "reproduced": 2, "attested": 3}

    min_trust_level = trust_hierarchy.get(min_trust_label, 1)

    records = []
    provenance = []
    seen_run_ids = set()

    # Scan input directory for manifests
    for manifest_path in input_dir.rglob("*.json"):
        try:
            with open(manifest_path) as f:
                manifest = json.load(f)

            # Check trust label
            trust_label = manifest.get("validation", {}).get("trust_label", "submitted")
            trust_level = trust_hierarchy.get(trust_label, 0)

            if trust_level < min_trust_level:
                continue

            # Check for duplicates
            run_id = manifest.get("run_id")
            if not run_id or not RUN_ID_RE.match(run_id):
                continue
            if run_id in seen_run_ids:
                continue

            seen_run_ids.add(run_id)

            # Add record
            record = {
                "run_id": run_id,
                "trust_label": trust_label,
                "trust_label_timestamp": manifest.get("created_at"),
                "source_artifact": str(manifest_path.relative_to(input_dir)),
                "validation_status": "passed",
                "manifest": manifest,
            }

            records.append(record)

            # Add provenance
            provenance.append(
                {
                    "run_id": run_id,
                    "source_artifact": str(manifest_path),
                    "trust_label": trust_label,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        except Exception as e:
            print(f"⚠️  Error processing {manifest_path}: {e}")

    # Sort records by run_id for deterministic output
    records.sort(key=lambda r: r["run_id"])

    # Create dataset
    dataset = {
        "dataset_version": version or "dataset-v1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records),
        "records": records,
    }

    # Write dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = output_dir / "dataset.json"
    with open(dataset_path, "w") as f:
        json.dump(dataset, f, indent=2)

    # Write index
    index_path = output_dir / "index.json"
    index = {
        "dataset_version": dataset["dataset_version"],
        "record_count": len(records),
        "run_ids": [r["run_id"] for r in records],
    }
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    # Write provenance
    provenance_path = output_dir / "provenance.json"
    with open(provenance_path, "w") as f:
        json.dump(provenance, f, indent=2)

    print(f"✅ Dataset generated: {dataset_path}")
    print(f"   Records: {len(records)}")
    print(f"   Version: {dataset['dataset_version']}")

    return dataset


def main():
    """Main entry point."""
    if len(sys.argv) < 3:
        print(
            "Usage: generate_benchmark_dataset.py <input_dir> <output_dir> [version]",
            file=sys.stderr,
        )
        sys.exit(1)

    input_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    version = sys.argv[3] if len(sys.argv) > 3 else None

    if not input_dir.exists():
        print(f"❌ Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(2)

    if not input_dir.is_dir():
        print(f"❌ Input path is not a directory: {input_dir}", file=sys.stderr)
        sys.exit(2)

    try:
        generate_dataset(input_dir, output_dir, version=version)
    except PermissionError:
        print(f"❌ Permission denied writing to: {output_dir}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"❌ Error generating dataset: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
