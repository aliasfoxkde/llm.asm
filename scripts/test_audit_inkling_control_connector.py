#!/usr/bin/env python3
"""Tests for audit_inkling_control_connector parsing and validation."""

from __future__ import annotations

from audit_inkling_control_connector import REQUIRED_TENSORS, TRACE_SHA256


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
