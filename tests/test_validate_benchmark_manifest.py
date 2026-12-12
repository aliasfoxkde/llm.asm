#!/usr/bin/env python3
"""Tests for validate_benchmark_manifest.py"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from validate_benchmark_manifest import (  # noqa: E402
    validate_schema,
    validate_hashes,
    validate_ranges,
    validate_measurements,
    validate_manifest,
)


def test_validate_schema_valid():
    """Test schema validation with valid manifest."""
    manifest = {
        "schema_version": "llm.asm.public-run/v1",
        "run_id": "a" * 64,
        "created_at": "2026-12-09T12:00:00Z",
        "protocol": {"id": "test", "version": "1.0"},
        "suite": {"id": "test-suite", "version": "1.0", "scenario": "test"},
        "runtime": {
            "name": "test",
            "version": "1.0",
            "commit": "abc123",
            "binary_sha256": "b" * 64,
            "build_profile": "native_tuned",
            "dirty_tree": False,
        },
        "model": {
            "id": "test-model",
            "revision": "v1",
            "sha256": "c" * 64,
            "quantization": "q8_0",
        },
        "deployment": {
            "mode": "native_host",
            "backend": "cpu_simd",
            "locality": "local",
        },
        "hardware": {
            "cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"},
            "memory_gib": 16,
        },
        "workload": {
            "input_tokens": 128,
            "requested_output_tokens": 128,
            "concurrency": 1,
            "warmups": 1,
            "repetitions": 3,
        },
        "status": "completed",
        "validation": {
            "trust_label": "submitted",
            "trust_label_timestamp": "2026-12-09T12:00:00Z",
        },
    }

    errors = validate_schema(manifest, Path("dummy"))
    assert len(errors) == 0


def test_validate_schema_missing_fields():
    """Test schema validation with missing fields."""
    manifest = {"schema_version": "llm.asm.public-run/v1"}

    errors = validate_schema(manifest, Path("dummy"))
    assert len(errors) > 0
    assert any("Missing required field" in e for e in errors)


def test_validate_schema_invalid_run_id():
    """Test schema validation with invalid run_id."""
    manifest = {
        "schema_version": "llm.asm.public-run/v1",
        "run_id": "invalid",
        "created_at": "2026-12-09T12:00:00Z",
        "protocol": {"id": "test", "version": "1.0"},
        "suite": {"id": "test-suite", "version": "1.0", "scenario": "test"},
        "runtime": {
            "name": "test",
            "version": "1.0",
            "commit": "abc123",
            "binary_sha256": "b" * 64,
            "build_profile": "native_tuned",
            "dirty_tree": False,
        },
        "model": {
            "id": "test-model",
            "revision": "v1",
            "sha256": "c" * 64,
            "quantization": "q8_0",
        },
        "deployment": {
            "mode": "native_host",
            "backend": "cpu_simd",
            "locality": "local",
        },
        "hardware": {
            "cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"},
            "memory_gib": 16,
        },
        "workload": {
            "input_tokens": 128,
            "requested_output_tokens": 128,
            "concurrency": 1,
            "warmups": 1,
            "repetitions": 3,
        },
        "status": "completed",
        "validation": {
            "trust_label": "submitted",
            "trust_label_timestamp": "2026-12-09T12:00:00Z",
        },
    }

    errors = validate_schema(manifest, Path("dummy"))
    assert any("Invalid run_id" in e for e in errors)


def test_validate_hashes_valid():
    """Test hash validation with valid hashes."""
    manifest = {"runtime": {"binary_sha256": "a" * 64}, "model": {"sha256": "b" * 64}}

    errors = validate_hashes(manifest)
    assert len(errors) == 0


def test_validate_hashes_invalid():
    """Test hash validation with invalid hashes."""
    manifest = {
        "runtime": {"binary_sha256": "invalid"},
        "model": {"sha256": "also-invalid"},
    }

    errors = validate_hashes(manifest)
    assert len(errors) == 2


def test_validate_ranges_valid():
    """Test range validation with valid values."""
    manifest = {
        "workload": {
            "input_tokens": 128,
            "requested_output_tokens": 128,
            "concurrency": 1,
            "warmups": 1,
            "repetitions": 3,
        }
    }

    errors = validate_ranges(manifest)
    assert len(errors) == 0


def test_validate_ranges_invalid():
    """Test range validation with invalid values."""
    manifest = {
        "workload": {
            "input_tokens": -1,
            "requested_output_tokens": 0,
            "concurrency": 0,
            "warmups": -1,
            "repetitions": 0,
        }
    }

    errors = validate_ranges(manifest)
    assert len(errors) == 5


def test_validate_measurements_valid():
    """Test measurement validation with valid values."""
    manifest = {"measurements": [{"value": 100.0}, {"value": 200.0}]}

    errors = validate_measurements(manifest)
    assert len(errors) == 0


def test_validate_measurements_invalid():
    """Test measurement validation with invalid values."""
    manifest = {"measurements": [{"value": -10.0}, {"value": 2000000.0}]}

    errors = validate_measurements(manifest)
    assert len(errors) == 2


def test_validate_manifest():
    """Test complete manifest validation."""
    manifest = {
        "schema_version": "llm.asm.public-run/v1",
        "run_id": "a" * 64,
        "created_at": "2026-12-09T12:00:00Z",
        "protocol": {"id": "test", "version": "1.0"},
        "suite": {"id": "test-suite", "version": "1.0", "scenario": "test"},
        "runtime": {
            "name": "test",
            "version": "1.0",
            "commit": "abc123",
            "binary_sha256": "b" * 64,
            "build_profile": "native_tuned",
            "dirty_tree": False,
        },
        "model": {
            "id": "test-model",
            "revision": "v1",
            "sha256": "c" * 64,
            "quantization": "q8_0",
        },
        "deployment": {
            "mode": "native_host",
            "backend": "cpu_simd",
            "locality": "local",
        },
        "hardware": {
            "cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"},
            "memory_gib": 16,
        },
        "workload": {
            "input_tokens": 128,
            "requested_output_tokens": 128,
            "concurrency": 1,
            "warmups": 1,
            "repetitions": 3,
        },
        "status": "completed",
        "validation": {
            "trust_label": "submitted",
            "trust_label_timestamp": "2026-12-09T12:00:00Z",
        },
    }

    errors = validate_manifest(manifest, Path("dummy"), Path("dummy"))
    assert len(errors) == 0


def test_validate_main_missing_args(monkeypatch):
    """main() exits 1 with no arguments."""
    from validate_benchmark_manifest import main

    monkeypatch.setattr(sys, "argv", ["validate_benchmark_manifest.py"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_validate_main_missing_file(monkeypatch):
    """main() exits 2 when manifest file does not exist."""
    from validate_benchmark_manifest import main

    monkeypatch.setattr(
        sys, "argv", ["validate_benchmark_manifest.py", "/nonexistent.json"]
    )
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_validate_main_invalid_json(monkeypatch, tmp_path):
    """main() exits 2 on malformed JSON."""
    from validate_benchmark_manifest import main

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setattr(sys, "argv", ["validate_benchmark_manifest.py", str(bad)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_validate_main_valid_manifest(monkeypatch):
    """main() exits 0 for a valid manifest."""
    from validate_benchmark_manifest import main

    fixture = (
        Path(__file__).parent.parent
        / "docs"
        / "formats"
        / "fixtures"
        / "manifest-protocol-valid.json"
    )
    if not fixture.exists():
        pytest.skip("fixture not present")
    monkeypatch.setattr(sys, "argv", ["validate_benchmark_manifest.py", str(fixture)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 0


def test_validate_main_invalid_manifest(monkeypatch, tmp_path):
    """main() exits 1 for a manifest with validation errors."""
    import json
    from validate_benchmark_manifest import main

    bad = tmp_path / "bad_manifest.json"
    bad.write_text(json.dumps({"schema_version": "wrong", "run_id": "short"}))
    monkeypatch.setattr(sys, "argv", ["validate_benchmark_manifest.py", str(bad)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
