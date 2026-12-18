#!/usr/bin/env python3
"""Tests for validate_benchmark_manifest imports."""

from __future__ import annotations

import validate_benchmark_manifest


def test_module_imports() -> None:
    """validate_benchmark_manifest module can be imported."""
    assert hasattr(validate_benchmark_manifest, "validate_schema")
    assert hasattr(validate_benchmark_manifest, "validate_hashes")
    assert hasattr(validate_benchmark_manifest, "validate_ranges")
    assert hasattr(validate_benchmark_manifest, "validate_measurements")
    assert hasattr(validate_benchmark_manifest, "validate_manifest")
    assert hasattr(validate_benchmark_manifest, "main")
