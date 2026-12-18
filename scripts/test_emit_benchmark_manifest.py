#!/usr/bin/env python3
"""Tests for emit_benchmark_manifest constants."""

from __future__ import annotations

from emit_benchmark_manifest import RUN_ID_RE


def test_run_id_re_pattern() -> None:
    """RUN_ID_RE is a compiled regex pattern."""
    assert hasattr(RUN_ID_RE, "match")
    assert hasattr(RUN_ID_RE, "search")
