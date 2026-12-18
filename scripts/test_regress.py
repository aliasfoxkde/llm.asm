#!/usr/bin/env python3
"""Tests for regress constants."""

from __future__ import annotations

from regress import GOLDEN, PROMPTS, ROOT


def test_root_path() -> None:
    """ROOT is a non-empty string."""
    assert isinstance(ROOT, str)
    assert len(ROOT) > 0


def test_golden_path() -> None:
    """GOLDEN is a non-empty string."""
    assert isinstance(GOLDEN, str)
    assert len(GOLDEN) > 0


def test_prompts_structure() -> None:
    """PROMPTS is a dict with expected keys."""
    assert isinstance(PROMPTS, dict)
    assert "chat_short" in PROMPTS
    assert "chat_think" in PROMPTS
    assert "raw" in PROMPTS
    assert "long" in PROMPTS
    for _key, value in PROMPTS.items():
        assert isinstance(value, list)
        assert len(value) > 0
