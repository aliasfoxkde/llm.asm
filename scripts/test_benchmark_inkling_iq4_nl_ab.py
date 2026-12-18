#!/usr/bin/env python3
"""Tests for benchmark_inkling_iq4_nl_ab helpers."""

from __future__ import annotations

from benchmark_inkling_iq4_nl_ab import summarize


def test_summarize_structure() -> None:
    """summarize returns expected keys."""
    values = [1.0, 2.0, 3.0]
    result = summarize(values)
    assert isinstance(result, dict)
    assert "median" in result
    assert "min" in result
    assert "max" in result
