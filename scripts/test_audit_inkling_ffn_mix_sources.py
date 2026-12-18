#!/usr/bin/env python3
"""Tests for audit_inkling_ffn_mix_sources constants and audit function."""

from __future__ import annotations

from pathlib import Path

import pytest
from audit_inkling_ffn_mix_sources import SLOTS, TOKENS, TRACE_SHA256, WIDTH, audit


def test_trace_sha256_format() -> None:
    """TRACE_SHA256 is a valid hex string."""
    assert len(TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in TRACE_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 2
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_audit_rejects_missing_source_root(tmp_path: Path) -> None:
    """audit raises subprocess error when source root does not exist."""
    import subprocess

    root = tmp_path / "nonexistent"
    trace = tmp_path / "trace.json"
    trace.write_text("{}")
    with pytest.raises(subprocess.CalledProcessError):
        audit(root, trace)


def test_width_value() -> None:
    """WIDTH is the expected integer."""
    assert WIDTH == 2304
    assert isinstance(WIDTH, int)


def test_tokens_value() -> None:
    """TOKENS is the expected integer."""
    assert TOKENS == 8
    assert isinstance(TOKENS, int)
