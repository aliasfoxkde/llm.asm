#!/usr/bin/env python3
"""Tests for session_restore_validation constants."""

from __future__ import annotations

from session_restore_validation import _USER_TEXTS, ROOT, SYSTEM_TEXT, TOOLS


def test_root_path() -> None:
    """ROOT is a non-empty string."""
    assert isinstance(ROOT, str)
    assert len(ROOT) > 0


def test_system_text() -> None:
    """SYSTEM_TEXT is a non-empty string."""
    assert isinstance(SYSTEM_TEXT, str)
    assert len(SYSTEM_TEXT) > 0


def test_tools_structure() -> None:
    """TOOLS is a list."""
    assert isinstance(TOOLS, list)


def test_user_texts_structure() -> None:
    """_USER_TEXTS is a list of strings."""
    assert isinstance(_USER_TEXTS, list)
    assert len(_USER_TEXTS) > 0
    for text in _USER_TEXTS:
        assert isinstance(text, str)
