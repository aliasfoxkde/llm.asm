#!/usr/bin/env python3
"""Tests for emit_benchmark_manifest constants and manifest emission."""

from __future__ import annotations

import json
from pathlib import Path

from emit_benchmark_manifest import RUN_ID_RE, compute_sha256, emit_manifest


def test_run_id_re_pattern() -> None:
    """RUN_ID_RE is a compiled regex pattern."""
    assert hasattr(RUN_ID_RE, "match")
    assert hasattr(RUN_ID_RE, "search")


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    import hashlib

    content = b"benchmark payload"
    path = tmp_path / "payload.bin"
    path.write_bytes(content)
    assert compute_sha256(path) == hashlib.sha256(content).hexdigest()


def test_emit_manifest_writes_schema_manifest(tmp_path: Path) -> None:
    run_id = "a" * 64
    assert RUN_ID_RE.match(run_id)
    output = tmp_path / "manifest.json"
    emit_manifest(
        run_id=run_id,
        protocol={"protocol_id": "p1"},
        suite={"suite_id": "s1"},
        runtime={"runtime_id": "r1"},
        model={"model_id": "m1"},
        deployment={"deployment_mode": "native_tuned"},
        hardware={"device_id": "cpu0"},
        workload={"workload_id": "w1"},
        measurements=[],
        quality={"quality_status": "pass"},
        reliability={"reliability_status": "pass"},
        status="complete",
        validation={"validation_status": "pass"},
        output_path=output,
    )
    manifest = json.loads(output.read_text())
    assert manifest["schema_version"] == "llm.asm.public-run/v1"
    assert manifest["run_id"] == run_id
    assert manifest["status"] == "complete"
