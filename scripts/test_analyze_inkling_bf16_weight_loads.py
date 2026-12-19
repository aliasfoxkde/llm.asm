#!/usr/bin/env python3
"""Tests for analyze_inkling_bf16_weight_loads constants."""

from __future__ import annotations

from analyze_inkling_bf16_weight_loads import require, section


def test_section_returns_string() -> None:
    """section returns a string."""
    result = section("start\ncontent\nend", "start", "end")
    assert isinstance(result, str)


def test_require_passes() -> None:
    """require does not raise when pattern matches."""
    require(r"test", "test content", "test description")


def test_require_raises() -> None:
    """require raises ValueError when pattern does not match."""
    try:
        require(r"nomatch", "test content", "test description")
    except ValueError:
        pass
    else:
        raise AssertionError("should have raised")
