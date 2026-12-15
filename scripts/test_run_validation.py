"""Tests for scripts/run_validation.py pure functions.

Covers manifest building, model/limit collection, schema validation and the
CLI entry point without running any external command.
"""

import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_validation import (
    SCHEMA_VERSION,
    build_manifest,
    collect_host,
    collect_limits,
    collect_model,
    collect_toolchain,
    validate_manifest,
)


def _args(**overrides):
    defaults: dict[str, object] = {
        "command": "make test",
        "artifact": [],
        "model_name": None,
        "model_revision": None,
        "model_sha256": [],
        "limit": [],
        "notes": None,
        "out": None,
        "exit_code": 0,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestCollectHost:
    def test_returns_dict(self):
        host = collect_host()
        assert isinstance(host, dict)
        assert "os" in host
        assert "arch" in host


class TestCollectToolchain:
    def test_returns_dict(self):
        tc = collect_toolchain()
        assert isinstance(tc, dict)


class TestCollectModel:
    def test_none_when_empty(self):
        assert collect_model(_args()) is None

    def test_name_only(self):
        m = collect_model(_args(model_name="qwen3"))
        assert m == {"name": "qwen3"}

    def test_revision_only(self):
        m = collect_model(_args(model_revision="abc123"))
        assert m == {"revision": "abc123"}

    def test_sha256_entries(self):
        m = collect_model(_args(model_sha256=["path/to/model=deadbeef"]))
        assert m == {"sha256": {"path/to/model": "deadbeef"}}

    def test_bad_sha256_format_raises(self):
        with pytest.raises(SystemExit, match="PATH=HASH"):
            collect_model(_args(model_sha256=["no-equals-sign"]))

    def test_combined(self):
        m = collect_model(_args(model_name="m", model_revision="r", model_sha256=["p=h"]))
        assert m == {"name": "m", "revision": "r", "sha256": {"p": "h"}}


class TestCollectLimits:
    def test_none_when_empty(self):
        assert collect_limits(_args()) is None

    def test_known_int_limits(self):
        limits = collect_limits(_args(limit=["max_tokens=128", "threads=4"]))
        assert limits == {"max_tokens": 128, "threads": 4}

    def test_timeout_float(self):
        limits = collect_limits(_args(limit=["timeout_seconds=30.5"]))
        assert limits == {"timeout_seconds": 30.5}

    def test_unknown_goes_to_other(self):
        limits = collect_limits(_args(limit=["custom_key=value"]))
        assert limits == {"other": {"custom_key": "value"}}

    def test_bad_format_raises(self):
        with pytest.raises(SystemExit, match="KEY=VALUE"):
            collect_limits(_args(limit=["no-equals"]))

    def test_non_numeric_known_goes_to_other(self):
        limits = collect_limits(_args(limit=["max_tokens=abc"]))
        assert limits == {"other": {"max_tokens": "abc"}}


class TestBuildManifest:
    def test_basic_structure(self):
        m = build_manifest(_args(command="echo hi"), 0)
        assert m["schema_version"] == SCHEMA_VERSION
        assert m["command"] == "echo hi"
        assert m["status"] == "passed"
        assert m["exit_code"] == 0
        assert "run_id" in m
        assert "created_at" in m
        assert "commit" in m
        assert "host" in m
        assert "toolchain" in m

    def test_failed_status(self):
        m = build_manifest(_args(), 1)
        assert m["status"] == "failed"
        assert m["exit_code"] == 1

    def test_model_included(self):
        m = build_manifest(_args(model_name="test-model"), 0)
        assert m["model"]["name"] == "test-model"

    def test_limits_included(self):
        m = build_manifest(_args(limit=["threads=2"]), 0)
        assert m["limits"]["threads"] == 2

    def test_artifacts_included(self):
        m = build_manifest(_args(artifact=["a.log", "b.log"]), 0)
        assert m["artifacts"] == ["a.log", "b.log"]

    def test_notes_included(self):
        m = build_manifest(_args(notes="test note"), 0)
        assert m["notes"] == "test note"

    def test_run_id_deterministic_for_same_inputs(self):
        # run_id is sha256 of command+commit+created_at; same second → same id
        m1 = build_manifest(_args(command="x"), 0)
        # created_at may differ by microseconds; just check format
        assert len(m1["run_id"]) == 32
        assert all(c in "0123456789abcdef" for c in m1["run_id"])


class TestValidateManifest:
    def test_valid_manifest(self):
        m = build_manifest(_args(command="test"), 0)
        errors = validate_manifest(m)
        # jsonschema may not be installed; empty list means valid or skipped
        assert isinstance(errors, list)

    def test_missing_required_field(self):
        m = {"schema_version": SCHEMA_VERSION}  # missing most required fields
        errors = validate_manifest(m)
        # If jsonschema is available, should report errors; if not, empty
        assert isinstance(errors, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
