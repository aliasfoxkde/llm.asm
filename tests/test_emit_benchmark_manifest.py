#!/usr/bin/env python3
"""Tests for emit_benchmark_manifest.py"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from emit_benchmark_manifest import compute_sha256, emit_manifest


def test_compute_sha256():
    """Test SHA256 computation."""
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
        f.write("test content")
        f.flush()

        hash1 = compute_sha256(Path(f.name))
        assert len(hash1) == 64
        assert all(c in "0123456789abcdef" for c in hash1)

        Path(f.name).unlink()


def test_compute_sha256_file_not_found():
    """Test SHA256 with missing file."""
    with pytest.raises(SystemExit) as exc_info:
        compute_sha256(Path("/nonexistent/file"))
    assert exc_info.value.code == 2


def test_emit_manifest():
    """Test manifest emission."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "manifest.json"

        emit_manifest(
            run_id="a" * 64,
            protocol={"id": "test", "version": "1.0"},
            suite={"id": "test-suite", "version": "1.0", "scenario": "test"},
            runtime={
                "name": "test",
                "version": "1.0",
                "commit": "abc123",
                "binary_sha256": "b" * 64,
                "build_profile": "native_tuned",
                "dirty_tree": False,
            },
            model={
                "id": "test-model",
                "revision": "v1",
                "sha256": "c" * 64,
                "quantization": "q8_0",
            },
            deployment={"mode": "native_host", "backend": "cpu_simd", "locality": "local"},
            hardware={"cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"}, "memory_gib": 16},
            workload={
                "input_tokens": 128,
                "requested_output_tokens": 128,
                "concurrency": 1,
                "warmups": 1,
                "repetitions": 3,
            },
            measurements=[{"metric": "test", "unit": "ms", "statistic": "median", "value": 100.0}],
            quality={"gate_result": "pass"},
            reliability={"sample_count": 3, "spread": "std_dev"},
            status="completed",
            validation={
                "trust_label": "submitted",
                "trust_label_timestamp": "2026-12-09T12:00:00Z",
            },
            output_path=output_path,
        )

        assert output_path.exists()

        with open(output_path) as f:
            manifest = json.load(f)

        assert manifest["schema_version"] == "llm.asm.public-run/v1"
        assert manifest["run_id"] == "a" * 64
        assert manifest["protocol"]["id"] == "test"
        assert manifest["status"] == "completed"


def test_emit_manifest_creates_parent_dirs():
    """Test that emit_manifest creates parent directories."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "nested" / "dir" / "manifest.json"

        emit_manifest(
            run_id="d" * 64,
            protocol={"id": "test", "version": "1.0"},
            suite={"id": "test-suite", "version": "1.0", "scenario": "test"},
            runtime={
                "name": "test",
                "version": "1.0",
                "commit": "abc123",
                "binary_sha256": "e" * 64,
                "build_profile": "native_tuned",
                "dirty_tree": False,
            },
            model={
                "id": "test-model",
                "revision": "v1",
                "sha256": "f" * 64,
                "quantization": "q8_0",
            },
            deployment={"mode": "native_host", "backend": "cpu_simd", "locality": "local"},
            hardware={"cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"}, "memory_gib": 16},
            workload={
                "input_tokens": 128,
                "requested_output_tokens": 128,
                "concurrency": 1,
                "warmups": 1,
                "repetitions": 3,
            },
            measurements=[],
            quality={"gate_result": "pass"},
            reliability={"sample_count": 3, "spread": "std_dev"},
            status="completed",
            validation={
                "trust_label": "submitted",
                "trust_label_timestamp": "2026-12-09T12:00:00Z",
            },
            output_path=output_path,
        )

        assert output_path.exists()
