#!/usr/bin/env python3
"""Tests for emit_benchmark_manifest.py"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from emit_benchmark_manifest import compute_sha256, emit_manifest  # noqa: E402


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
            deployment={
                "mode": "native_host",
                "backend": "cpu_simd",
                "locality": "local",
            },
            hardware={
                "cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"},
                "memory_gib": 16,
            },
            workload={
                "input_tokens": 128,
                "requested_output_tokens": 128,
                "concurrency": 1,
                "warmups": 1,
                "repetitions": 3,
            },
            measurements=[
                {"metric": "test", "unit": "ms", "statistic": "median", "value": 100.0}
            ],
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
            deployment={
                "mode": "native_host",
                "backend": "cpu_simd",
                "locality": "local",
            },
            hardware={
                "cpu": {"vendor": "Test", "model": "CPU", "isa": "avx2"},
                "memory_gib": 16,
            },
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


def test_emit_main_wrong_arg_count(monkeypatch):
    """main() exits 1 when argument count is not exactly 1."""
    from emit_benchmark_manifest import main

    monkeypatch.setattr(sys, "argv", ["emit_benchmark_manifest.py"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_emit_main_missing_input(monkeypatch):
    """main() exits 2 when input file does not exist."""
    from emit_benchmark_manifest import main

    monkeypatch.setattr(
        sys, "argv", ["emit_benchmark_manifest.py", "/nonexistent.json"]
    )
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_emit_main_invalid_json(monkeypatch, tmp_path):
    """main() exits 2 on malformed JSON input."""
    from emit_benchmark_manifest import main

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setattr(sys, "argv", ["emit_benchmark_manifest.py", str(bad)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_emit_main_missing_required_field(monkeypatch, tmp_path):
    """main() exits 2 when a required field is missing."""
    import json
    from emit_benchmark_manifest import main

    inp = tmp_path / "in.json"
    inp.write_text(json.dumps({"protocol": {"id": "x", "version": "1"}}))
    monkeypatch.setattr(sys, "argv", ["emit_benchmark_manifest.py", str(inp)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_emit_main_success(monkeypatch, tmp_path):
    """main() emits a manifest from a valid input."""
    import json
    from emit_benchmark_manifest import main

    inp = tmp_path / "in.json"
    inp.write_text(
        json.dumps(
            {
                "run_id": "a" * 64,
                "protocol": {"id": "test", "version": "1.0"},
                "suite": {"id": "s", "version": "1.0", "scenario": "test"},
                "runtime": {"name": "r", "version": "1.0", "commit": "abc"},
                "model": {"id": "m", "revision": "v1", "quantization": "q8_0"},
                "deployment": {
                    "mode": "native_host",
                    "backend": "cpu_simd",
                    "locality": "local",
                },
                "hardware": {
                    "cpu": {"vendor": "T", "model": "C", "isa": "avx2"},
                    "memory_gib": 16,
                },
                "workload": {
                    "input_tokens": 128,
                    "requested_output_tokens": 128,
                    "concurrency": 1,
                },
                "output_path": str(tmp_path / "manifest.json"),
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["emit_benchmark_manifest.py", str(inp)])
    main()
    assert (tmp_path / "manifest.json").exists()
