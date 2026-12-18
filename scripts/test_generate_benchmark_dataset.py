#!/usr/bin/env python3
"""Tests for generate_benchmark_dataset constants."""

from __future__ import annotations

from generate_benchmark_dataset import RUN_ID_RE


def test_run_id_re_pattern() -> None:
    """RUN_ID_RE is a compiled regex pattern."""
    assert hasattr(RUN_ID_RE, "match")
    assert hasattr(RUN_ID_RE, "search")
