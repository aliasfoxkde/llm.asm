#!/usr/bin/env python3
"""Tests for verify_inkling_iq3_xxs_gate_up_row constants."""

from __future__ import annotations

from verify_inkling_iq3_xxs_gate_up_row import (
    ATOL,
    EXPERT_COUNT,
    ROWS_TO_CHECK,
    TRACE_SHA256,
)


def test_trace_sha256_format() -> None:
    """TRACE_SHA256 is a valid hex string."""
    assert isinstance(TRACE_SHA256, str)
    assert len(TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in TRACE_SHA256)


def test_expert_count_value() -> None:
    """EXPERT_COUNT is the expected integer."""
    assert isinstance(EXPERT_COUNT, int)
    assert EXPERT_COUNT == 128


def test_rows_to_check_structure() -> None:
    """ROWS_TO_CHECK is a tuple of integers."""
    assert isinstance(ROWS_TO_CHECK, tuple)
    assert len(ROWS_TO_CHECK) == 6
    for row in ROWS_TO_CHECK:
        assert isinstance(row, int)


def test_atol_value() -> None:
    """ATOL is the expected float."""
    assert isinstance(ATOL, float)
    assert ATOL == 1e-5
