#!/usr/bin/env python3
"""Tests for session_benchmark constants."""

from __future__ import annotations

from session_benchmark import (
    _TOOL_TURNS,
    _USER_TEXTS,
    ROOT,
    SYSTEM_TEXT,
    TOOLS,
    _assistant_text,
    _user_text,
    pct,
    summarize,
)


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


def test_tool_turns_structure() -> None:
    """_TOOL_TURNS is a set of integers."""
    assert isinstance(_TOOL_TURNS, set)
    assert len(_TOOL_TURNS) > 0
    for turn in _TOOL_TURNS:
        assert isinstance(turn, int)


def test_pct_empty_list() -> None:
    """pct returns None for empty list."""
    assert pct([], 50) is None


def test_pct_single_value() -> None:
    """pct returns the value for single-element list."""
    assert pct([5.0], 50) == 5.0


def test_pct_percentiles() -> None:
    """pct computes correct percentiles."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert pct(values, 0) == 1.0
    assert pct(values, 50) == 3.0
    assert pct(values, 100) == 5.0


def test_summarize_empty_list() -> None:
    """summarize returns empty dict for empty list."""
    assert summarize([]) == {}


def test_summarize_basic() -> None:
    """summarize computes correct statistics."""
    values = [1.0, 2.0, 3.0]
    result = summarize(values)
    assert result["n"] == 3
    assert result["min"] == 1.0
    assert result["max"] == 3.0
    assert result["median"] == 2.0
    assert result["mean"] == 2.0


def test_user_text_wraps() -> None:
    """_user_text wraps around the list."""
    text0 = _user_text(0)
    text_len = len(_USER_TEXTS)
    text_wrapped = _user_text(text_len)
    assert text0 == text_wrapped


def test_assistant_text_format() -> None:
    """_assistant_text includes turn number and varies length."""
    text0 = _assistant_text(0)
    text1 = _assistant_text(1)
    assert "Turn 0:" in text0
    assert "Turn 1:" in text1
    assert len(text1) > len(text0)  # turn 1 has extra detail
