#!/usr/bin/env python3
"""Tests for bench_cpu_baseline helpers."""

from __future__ import annotations

from bench_cpu_baseline import loadavg, parse_policy


def test_loadavg_returns_list() -> None:
    """loadavg returns a list of floats."""
    result = loadavg()
    assert isinstance(result, list)
    assert len(result) == 3
    for value in result:
        assert isinstance(value, float)


def test_parse_policy_valid() -> None:
    """parse_policy parses valid policy strings."""
    name, cpus = parse_policy("all=0-3")
    assert name == "all"
    assert cpus == "0-3"


def test_parse_policy_invalid() -> None:
    """parse_policy raises ArgumentTypeError for invalid strings."""
    import argparse

    import pytest

    with pytest.raises(argparse.ArgumentTypeError):
        parse_policy("invalid")
