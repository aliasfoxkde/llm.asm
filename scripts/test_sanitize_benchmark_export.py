#!/usr/bin/env python3
"""Tests for sanitize_benchmark_export constants and helper functions."""

from __future__ import annotations

from sanitize_benchmark_export import (
    DEFAULT_ALLOWLIST,
    get_nested_value,
    preview_export,
    set_nested_value,
)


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


def test_get_nested_value_simple() -> None:
    """get_nested_value retrieves simple key."""
    data = {"key": "value"}
    assert get_nested_value(data, "key") == "value"


def test_get_nested_value_nested() -> None:
    """get_nested_value retrieves nested key using dot notation."""
    data = {"a": {"b": {"c": 42}}}
    assert get_nested_value(data, "a.b.c") == 42


def test_get_nested_value_missing() -> None:
    """get_nested_value returns None for missing key."""
    data = {"a": {"b": 1}}
    assert get_nested_value(data, "a.c") is None
    assert get_nested_value(data, "x.y.z") is None


def test_set_nested_value_simple() -> None:
    """set_nested_value sets simple key."""
    data: dict = {}
    set_nested_value(data, "key", "value")
    assert data == {"key": "value"}


def test_set_nested_value_nested() -> None:
    """set_nested_value creates nested structure."""
    data: dict = {}
    set_nested_value(data, "a.b.c", 42)
    assert data == {"a": {"b": {"c": 42}}}


def test_preview_export_identifies_fields() -> None:
    """preview_export identifies exported and redacted fields."""
    manifest = {
        "schema_version": "v1",
        "run_id": "abc123",
        "host": {"hostname": "secret", "ip": "10.0.0.1"},
        "model": {"id": "test-model"},
    }
    preview = preview_export(manifest)
    assert "schema_version" in preview["exported_fields"]
    assert "run_id" in preview["exported_fields"]
    assert "model.id" in preview["exported_fields"]
    assert "host.hostname" in preview["redacted_fields"]
    assert "host.ip" in preview["redacted_fields"]
