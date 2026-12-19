#!/usr/bin/env python3
"""Tests for audit_inkling_control_connector parsing, validation and audit function."""

from __future__ import annotations

from pathlib import Path

import pytest
from audit_inkling_control_connector import REQUIRED_TENSORS, TRACE_SHA256, audit


def test_required_tensors_structure() -> None:
    """REQUIRED_TENSORS has expected structure."""
    assert len(REQUIRED_TENSORS) == 3
    for name, (type_id, rank, shape, byte_size) in REQUIRED_TENSORS.items():
        assert isinstance(name, str)
        assert isinstance(type_id, int)
        assert isinstance(rank, int)
        assert isinstance(shape, tuple)
        assert isinstance(byte_size, int)


def test_trace_sha256_format() -> None:
    """TRACE_SHA256 is a valid hex string."""
    assert len(TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in TRACE_SHA256)


def test_audit_rejects_missing_trace(tmp_path: Path) -> None:
    """audit raises FileNotFoundError when the control trace does not exist."""
    catalog_map = tmp_path / "catalog.json"
    catalog_map.write_text("{}")
    trace = tmp_path / "nonexistent.json"
    with pytest.raises(FileNotFoundError):
        audit(catalog_map, trace)


def test_audit_rejects_wrong_trace_hash(tmp_path: Path) -> None:
    """audit raises ValueError when the control trace hash differs."""
    catalog_map = tmp_path / "catalog.json"
    catalog_map.write_text("{}")
    trace = tmp_path / "trace.json"
    trace.write_text("{}")
    with pytest.raises(ValueError, match=r"P1\.263 controller trace hash mismatch"):
        audit(catalog_map, trace)
