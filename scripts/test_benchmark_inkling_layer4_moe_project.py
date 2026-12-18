#!/usr/bin/env python3
"""Tests for benchmark_inkling_layer4_moe_project helpers."""

from __future__ import annotations

from benchmark_inkling_layer4_moe_project import median_mad


def test_median_mad_structure() -> None:
    """median_mad returns expected keys."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = median_mad(values)
    assert isinstance(result, dict)
    assert "median" in result
    assert "mad" in result
