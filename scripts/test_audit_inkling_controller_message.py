#!/usr/bin/env python3
"""Tests for audit_inkling_controller_message constants and audit function."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from audit_inkling_controller_message import EXPECTED_TRACE_SHA256, audit


def test_expected_trace_sha256_format() -> None:
    """EXPECTED_TRACE_SHA256 is a valid hex string."""
    assert len(EXPECTED_TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in EXPECTED_TRACE_SHA256)


def test_audit_rejects_missing_source_root(tmp_path: Path) -> None:
    """audit raises subprocess error when source root does not exist."""
    root = tmp_path / "nonexistent"
    trace = tmp_path / "trace.json"
    trace.write_text("{}")
    with pytest.raises(subprocess.CalledProcessError):
        audit(root, trace)
