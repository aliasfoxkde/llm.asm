#!/usr/bin/env python3
"""Tests for verify_inkling_iq4_nl_moe_projection constants."""

from __future__ import annotations

from verify_inkling_iq4_nl_moe_projection import CHUNK_ROWS, ROOT, TOLERANCE


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(ROOT.parent))


def test_tolerance_value() -> None:
    """TOLERANCE is the expected float."""
    assert isinstance(TOLERANCE, float)
    assert TOLERANCE == 0.005


def test_chunk_rows_value() -> None:
    """CHUNK_ROWS is the expected integer."""
    assert isinstance(CHUNK_ROWS, int)
    assert CHUNK_ROWS == 1024
