#!/usr/bin/env python3
"""Tests for server constants."""

from __future__ import annotations

from server import ROOT, SERVER_VERSION, TOOL_CALL_RE


def test_root_path() -> None:
    """ROOT is a non-empty string."""
    assert isinstance(ROOT, str)
    assert len(ROOT) > 0


def test_server_version_format() -> None:
    """SERVER_VERSION is a 16-character hex string."""
    assert isinstance(SERVER_VERSION, str)
    assert len(SERVER_VERSION) == 16
    assert all(c in "0123456789abcdef" for c in SERVER_VERSION)


def test_tool_call_regex() -> None:
    """TOOL_CALL_RE is a compiled regex."""
    assert hasattr(TOOL_CALL_RE, "search")
    assert hasattr(TOOL_CALL_RE, "match")
