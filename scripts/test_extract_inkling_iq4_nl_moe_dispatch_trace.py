#!/usr/bin/env python3
"""Tests for extract_inkling_iq4_nl_moe_dispatch_trace constants."""

from __future__ import annotations

from extract_inkling_iq4_nl_moe_dispatch_trace import PROMPT, REVISION


def test_revision_format() -> None:
    """REVISION is a valid hex string."""
    assert len(REVISION) == 40
    assert all(c in "0123456789abcdef" for c in REVISION)


def test_prompt_value() -> None:
    """PROMPT is the expected string."""
    assert isinstance(PROMPT, str)
    assert PROMPT == "What is 1 + 1?"
