#!/usr/bin/env python3
"""Tests for audit_inkling_router_score_sources constants and audit function."""

from __future__ import annotations

from pathlib import Path

import pytest
from audit_inkling_router_score_sources import SLOTS, TRACE_SHA256, audit


def test_trace_sha256_format() -> None:
    """TRACE_SHA256 is a valid hex string."""
    assert len(TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in TRACE_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_audit_rejects_missing_model(tmp_path: Path) -> None:
    """audit raises ValueError when model file does not exist."""
    root = tmp_path / "root"
    root.mkdir()
    model = tmp_path / "nonexistent.bin"
    trace = tmp_path / "trace.json"
    trace.write_text("{}")
    with pytest.raises(FileNotFoundError):
        audit(root, model, trace)
