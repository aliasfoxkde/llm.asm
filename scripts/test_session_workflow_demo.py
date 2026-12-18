#!/usr/bin/env python3
"""Tests for session_workflow_demo constants."""

from __future__ import annotations

from session_workflow_demo import BIN, MODEL, ROOT, SYSTEM, TOKENIZER, TOOLS


def test_root_path() -> None:
    """ROOT is a non-empty string."""
    assert isinstance(ROOT, str)
    assert len(ROOT) > 0


def test_bin_path() -> None:
    """BIN is a non-empty string."""
    assert isinstance(BIN, str)
    assert len(BIN) > 0


def test_model_path() -> None:
    """MODEL is a non-empty string."""
    assert isinstance(MODEL, str)
    assert len(MODEL) > 0


def test_tokenizer_path() -> None:
    """TOKENIZER is a non-empty string."""
    assert isinstance(TOKENIZER, str)
    assert len(TOKENIZER) > 0


def test_tools_structure() -> None:
    """TOOLS is a list."""
    assert isinstance(TOOLS, list)


def test_system_text() -> None:
    """SYSTEM is a non-empty string."""
    assert isinstance(SYSTEM, str)
    assert len(SYSTEM) > 0
