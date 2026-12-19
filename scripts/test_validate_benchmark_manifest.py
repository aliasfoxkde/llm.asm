#!/usr/bin/env python3
"""Tests for validate_benchmark_manifest imports and validation functions."""

from __future__ import annotations

from pathlib import Path

import validate_benchmark_manifest
from validate_benchmark_manifest import (
    validate_hashes,
    validate_measurements,
    validate_ranges,
    validate_schema,
)


def test_module_imports() -> None:
    """validate_benchmark_manifest module can be imported."""
    assert hasattr(validate_benchmark_manifest, "validate_schema")
    assert hasattr(validate_benchmark_manifest, "validate_hashes")
    assert hasattr(validate_benchmark_manifest, "validate_ranges")
    assert hasattr(validate_benchmark_manifest, "validate_measurements")
    assert hasattr(validate_benchmark_manifest, "validate_manifest")
    assert hasattr(validate_benchmark_manifest, "main")


def test_validate_schema_detects_missing_fields() -> None:
    """validate_schema returns errors for missing required fields."""
    manifest: dict = {}
    errors = validate_schema(manifest, Path("schema.json"))
    assert len(errors) > 0
    assert any("Missing required field" in e for e in errors)


def test_validate_schema_detects_invalid_version() -> None:
    """validate_schema returns error for invalid schema_version."""
    manifest = {"schema_version": "wrong"}
    errors = validate_schema(manifest, Path("schema.json"))
    assert any("Invalid schema_version" in e for e in errors)


def test_validate_hashes_detects_invalid_hash() -> None:
    """validate_hashes returns error for invalid SHA256."""
    manifest = {
        "runtime": {"binary_sha256": "not-a-hash"},
        "model": {"sha256": "also-not-a-hash"},
    }
    errors = validate_hashes(manifest)
    assert len(errors) == 2
    assert any("Invalid runtime.binary_sha256" in e for e in errors)
    assert any("Invalid model.sha256" in e for e in errors)


def test_validate_hashes_accepts_valid_hash() -> None:
    """validate_hashes returns no errors for valid SHA256."""
    manifest = {
        "runtime": {"binary_sha256": "a" * 64},
        "model": {"sha256": "b" * 64},
    }
    errors = validate_hashes(manifest)
    assert errors == []


def test_validate_ranges_detects_negative_values() -> None:
    """validate_ranges returns errors for negative values."""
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


def test_validate_ranges_accepts_valid_values() -> None:
    """validate_ranges returns no errors for valid values."""
    manifest = {
        "workload": {
            "input_tokens": 10,
            "requested_output_tokens": 100,
            "concurrency": 1,
            "warmups": 0,
            "repetitions": 1,
        }
    }
    errors = validate_ranges(manifest)
    assert errors == []


def test_validate_measurements_detects_extreme_values() -> None:
    """validate_measurements returns errors for extreme values."""
    manifest = {
        "measurements": [
            {"value": -1},
            {"value": 2000000},
        ]
    }
    errors = validate_measurements(manifest)
    assert len(errors) == 2
    assert any("must be >= 0" in e for e in errors)
    assert any("extreme" in e for e in errors)
