#!/usr/bin/env python3
"""Tests for benchmark_inkling_bf16_generic_dispatch helpers."""

from __future__ import annotations

from benchmark_inkling_bf16_generic_dispatch import summarize


def test_summarize_structure() -> None:
    """summarize returns expected keys."""
    samples = [{"ns": 100}, {"ns": 200}, {"ns": 300}]
    result = summarize(samples, "ns")
    assert isinstance(result, dict)
    assert "min_ns" in result
    assert "max_ns" in result
    assert "median_ns" in result
