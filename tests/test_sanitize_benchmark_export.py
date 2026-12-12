#!/usr/bin/env python3
"""Tests for sanitize_benchmark_export.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from sanitize_benchmark_export import (
    get_nested_value,
    preview_export,
    sanitize_manifest,
    set_nested_value,
)


def test_get_nested_value():
    """Test nested value retrieval."""
    data = {"a": {"b": {"c": 123}}}
    assert get_nested_value(data, "a.b.c") == 123
    assert get_nested_value(data, "a.b") == {"c": 123}
    assert get_nested_value(data, "a.x") is None
    assert get_nested_value(data, "x") is None


def test_set_nested_value():
    """Test nested value setting."""
    data = {}
    set_nested_value(data, "a.b.c", 123)
    assert data == {"a": {"b": {"c": 123}}}

    set_nested_value(data, "a.b.d", 456)
    assert data == {"a": {"b": {"c": 123, "d": 456}}}


def test_sanitize_manifest():
    """Test manifest sanitization."""
    manifest = {
        "schema_version": "llm.asm.public-run/v1",
        "run_id": "a" * 64,
        "protocol": {"id": "test", "version": "1.0"},
        "suite": {"id": "test-suite", "version": "1.0", "scenario": "test"},
        "runtime": {"name": "test", "version": "1.0", "commit": "abc123"},
        "model": {"id": "test-model", "revision": "v1", "quantization": "q8_0"},
        "deployment": {"mode": "native_host", "backend": "cpu_simd", "locality": "local"},
        "hardware": {"cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"}, "memory_gib": 16},
        "workload": {
            "input_tokens": 128,
            "requested_output_tokens": 128,
            "concurrency": 1,
            "warmups": 1,
            "repetitions": 3,
        },
        "measurements": [{"metric": "test", "unit": "ms", "statistic": "median", "value": 100.0}],
        "quality": {"gate_result": "pass"},
        "status": "completed",
    }

    sanitized = sanitize_manifest(manifest)

    # Check that allowlisted fields are present
    assert sanitized["schema_version"] == "llm.asm.public-run/v1"
    assert sanitized["run_id"] == "a" * 64
    assert sanitized["protocol"]["id"] == "test"
    assert sanitized["status"] == "completed"


def test_preview_export():
    """Test export preview."""
    manifest = {
        "schema_version": "llm.asm.public-run/v1",
        "run_id": "a" * 64,
        "protocol": {"id": "test", "version": "1.0"},
        "suite": {"id": "test-suite", "version": "1.0", "scenario": "test"},
        "runtime": {"name": "test", "version": "1.0", "commit": "abc123"},
        "model": {"id": "test-model", "revision": "v1", "quantization": "q8_0"},
        "deployment": {"mode": "native_host", "backend": "cpu_simd", "locality": "local"},
        "hardware": {"cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"}, "memory_gib": 16},
        "workload": {
            "input_tokens": 128,
            "requested_output_tokens": 128,
            "concurrency": 1,
            "warmups": 1,
            "repetitions": 3,
        },
        "measurements": [{"metric": "test", "unit": "ms", "statistic": "median", "value": 100.0}],
        "quality": {"gate_result": "pass"},
        "status": "completed",
    }

    preview = preview_export(manifest)

    assert "exported_fields" in preview
    assert "redacted_fields" in preview
    assert len(preview["exported_fields"]) > 0
