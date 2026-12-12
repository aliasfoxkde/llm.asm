#!/usr/bin/env python3
"""Validate captured base-model LFS identities around adapter publication."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def validate_fingerprint(evidence: dict, adapter_config: dict) -> dict:
    snapshots = evidence.get("base_snapshots_at_or_before_adapter_publication", [])
    if len(snapshots) < 2:
        raise ValueError("at least two public base revisions required")
    publication = datetime.fromisoformat(
        evidence["adapter_publication_date"].replace("Z", "+00:00")
    )
    revisions = set()
    oids = set()
    sizes = set()
    for snapshot in snapshots:
        if datetime.fromisoformat(snapshot["commit_date"].replace("Z", "+00:00")) > publication:
            raise ValueError("base revision was published after the adapter")
        if snapshot["revision"] in revisions:
            raise ValueError("duplicate base revision snapshot")
        revisions.add(snapshot["revision"])
        if snapshot["weight_path"] != "model-00001-of-00001.safetensors":
            raise ValueError("unexpected base checkpoint weight path")
        if snapshot["weight_size"] != snapshot["weight_lfs_size"]:
            raise ValueError("base checkpoint size metadata differs")
        oids.add(snapshot["weight_lfs_oid"])
        sizes.add(snapshot["weight_lfs_size"])
    if len(oids) != 1 or len(sizes) != 1:
        raise ValueError("base checkpoint content changed across examined public revisions")
    if adapter_config.get("revision") is not None:
        raise ValueError("adapter config now pins a base revision; refresh this investigation")
    if evidence.get("exact_base_revision_pinned_by_adapter_config") is not False:
        raise ValueError("evidence must preserve the unpinned adapter revision status")
    return {
        "schema": "llm.asm.inkling-adapter-base-fingerprint-validation",
        "schema_version": 1,
        "public_revisions_checked": len(snapshots),
        "base_weight_lfs_oid": next(iter(oids)),
        "weight_size": next(iter(sizes)),
        "public_checkpoint_content_stable": True,
        "adapter_config_revision": adapter_config.get("revision"),
        "training_commit_resolved": False,
        "runtime_executable": False,
        "interpretation": "public base weight content is stable across checked revisions, but the training job's exact resolved commit is not recorded",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--adapter-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate_fingerprint(
        json.loads(args.evidence.read_text()), json.loads(args.adapter_config.read_text())
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['public_revisions_checked']} public snapshots share the same base weight object"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
