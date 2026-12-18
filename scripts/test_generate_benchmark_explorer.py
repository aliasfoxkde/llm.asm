#!/usr/bin/env python3
"""Tests for generate_benchmark_explorer constants."""

from __future__ import annotations

from generate_benchmark_explorer import (
    DISTRIBUTION_METRIC,
    PROVISIONAL_MIN_RUNS,
    RUN_ID_RE,
)


def test_run_id_re_pattern() -> None:
    """RUN_ID_RE is a compiled regex pattern."""
    assert hasattr(RUN_ID_RE, "match")
    assert hasattr(RUN_ID_RE, "search")


def test_provisional_min_runs_value() -> None:
    """PROVISIONAL_MIN_RUNS is a positive integer."""
    assert isinstance(PROVISIONAL_MIN_RUNS, int)
    assert PROVISIONAL_MIN_RUNS > 0


def test_distribution_metric_value() -> None:
    """DISTRIBUTION_METRIC is the expected string."""
    assert isinstance(DISTRIBUTION_METRIC, str)
    assert DISTRIBUTION_METRIC == "tokens_per_second"
