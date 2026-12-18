#!/usr/bin/env python3
"""Tests for sanitize_benchmark_export constants."""

from __future__ import annotations

from sanitize_benchmark_export import DEFAULT_ALLOWLIST


def test_default_allowlist_structure() -> None:
    """DEFAULT_ALLOWLIST is a set of strings."""
    assert isinstance(DEFAULT_ALLOWLIST, set)
    assert len(DEFAULT_ALLOWLIST) > 0
    for item in DEFAULT_ALLOWLIST:
        assert isinstance(item, str)
        assert len(item) > 0


def test_default_allowlist_contains_expected_keys() -> None:
    """DEFAULT_ALLOWLIST contains expected keys."""
    assert "schema_version" in DEFAULT_ALLOWLIST
    assert "run_id" in DEFAULT_ALLOWLIST
    assert "model.id" in DEFAULT_ALLOWLIST
    assert "hardware.cpu.vendor" in DEFAULT_ALLOWLIST
