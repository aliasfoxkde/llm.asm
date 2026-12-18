#!/usr/bin/env python3
"""Tests for audit_inkling_router_score_sources constants."""

from __future__ import annotations

from audit_inkling_router_score_sources import SLOTS, TRACE_SHA256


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
        assert len(slot) > 0
