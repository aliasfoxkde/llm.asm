#!/usr/bin/env python3
"""Tests for sanitize_benchmark_export.py"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from sanitize_benchmark_export import (  # noqa: E402
    get_nested_value,
    set_nested_value,
    sanitize_manifest,
    preview_export,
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
        "measurements": [
            {"metric": "test", "unit": "ms", "statistic": "median", "value": 100.0}
        ],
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
        "measurements": [
            {"metric": "test", "unit": "ms", "statistic": "median", "value": 100.0}
        ],
        "quality": {"gate_result": "pass"},
        "status": "completed",
    }

    preview = preview_export(manifest)

    assert "exported_fields" in preview
    assert "redacted_fields" in preview
    assert len(preview["exported_fields"]) > 0


def test_sanitize_redacts_prompt():
    """redact_prompt replaces workload.prompt when present."""
    manifest = {"workload": {"prompt": "secret prompt", "input_tokens": 10}}
    sanitized = sanitize_manifest(
        manifest, allowlist={"workload.prompt", "workload.input_tokens"}
    )
    assert sanitized["workload"]["prompt"] == "[REDACTED]"
    assert sanitized["workload"]["input_tokens"] == 10


def test_sanitize_redacts_response():
    """redact_response replaces measurement response text."""
    manifest = {"measurements": [{"metric": "m", "response": "secret output"}]}
    sanitized = sanitize_manifest(manifest, allowlist={"measurements"})
    assert sanitized["measurements"][0]["response"] == "[REDACTED]"


def test_sanitize_redacts_paths():
    """redact_paths replaces deployment os/kernel/image_digest."""
    manifest = {
        "deployment": {
            "mode": "container",
            "os": "Ubuntu",
            "kernel": "6.0",
            "image_digest": "sha256:abc",
        }
    }
    sanitized = sanitize_manifest(
        manifest,
        allowlist={
            "deployment.mode",
            "deployment.os",
            "deployment.kernel",
            "deployment.image_digest",
        },
    )
    assert sanitized["deployment"]["os"] == "[REDACTED]"
    assert sanitized["deployment"]["kernel"] == "[REDACTED]"
    assert sanitized["deployment"]["image_digest"] == "[REDACTED]"
    assert sanitized["deployment"]["mode"] == "container"


def test_sanitize_redacts_network():
    """redact_network replaces GPU serials."""
    manifest = {"hardware": {"gpus": [{"serial": "GPU-SERIAL-123", "model": "RTX"}]}}
    sanitized = sanitize_manifest(manifest, allowlist={"hardware.gpus"})
    assert sanitized["hardware"]["gpus"][0]["serial"] == "[REDACTED]"


def test_sanitize_redacts_user():
    """redact_user replaces contributor and notes."""
    manifest = {"contributor": "alice", "notes": "private notes"}
    sanitized = sanitize_manifest(manifest, allowlist={"contributor", "notes"})
    assert sanitized["contributor"] == "[REDACTED]"
    assert sanitized["notes"] == "[REDACTED]"


def test_sanitize_can_disable_redaction():
    """Disabling a redaction flag preserves the field."""
    manifest = {"workload": {"prompt": "visible prompt"}}
    sanitized = sanitize_manifest(
        manifest, allowlist={"workload.prompt"}, redact_prompt=False
    )
    assert sanitized["workload"]["prompt"] == "visible prompt"


def test_sanitize_main_missing_args(monkeypatch):
    """main() exits 1 with no arguments."""
    from sanitize_benchmark_export import main

    monkeypatch.setattr(sys, "argv", ["sanitize_benchmark_export.py"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_sanitize_main_missing_input(monkeypatch):
    """main() exits 2 when input file does not exist."""
    from sanitize_benchmark_export import main

    monkeypatch.setattr(
        sys, "argv", ["sanitize_benchmark_export.py", "/nonexistent.json"]
    )
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_sanitize_main_invalid_json(monkeypatch, tmp_path):
    """main() exits 2 on malformed JSON input."""
    from sanitize_benchmark_export import main

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setattr(sys, "argv", ["sanitize_benchmark_export.py", str(bad)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_sanitize_main_writes_output(monkeypatch, tmp_path):
    """main() writes sanitized manifest to output path."""
    from sanitize_benchmark_export import main

    inp = tmp_path / "in.json"
    inp.write_text(
        json.dumps(
            {
                "schema_version": "llm.asm.public-run/v1",
                "run_id": "a" * 64,
                "status": "completed",
            }
        )
    )
    out = tmp_path / "out" / "sanitized.json"
    monkeypatch.setattr(
        sys, "argv", ["sanitize_benchmark_export.py", str(inp), str(out)]
    )
    main()
    assert out.exists()
    assert json.loads(out.read_text())["run_id"] == "a" * 64


def test_sanitize_main_prints_to_stdout(monkeypatch, tmp_path, capsys):
    """main() prints sanitized JSON to stdout when no output path given."""
    from sanitize_benchmark_export import main

    inp = tmp_path / "in.json"
    inp.write_text(
        json.dumps({"schema_version": "llm.asm.public-run/v1", "run_id": "b" * 64})
    )
    monkeypatch.setattr(sys, "argv", ["sanitize_benchmark_export.py", str(inp)])
    main()
    assert "llm.asm.public-run/v1" in capsys.readouterr().out
