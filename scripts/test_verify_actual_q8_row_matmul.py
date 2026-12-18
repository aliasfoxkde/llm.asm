#!/usr/bin/env python3
"""Tests for verify_actual_q8_row_matmul constants."""

from __future__ import annotations

from verify_actual_q8_row_matmul import HARNESS, ROOT


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(HARNESS.parent))


def test_harness_path() -> None:
    """HARNESS is a Path object."""
    assert isinstance(HARNESS, type(ROOT / "test"))
