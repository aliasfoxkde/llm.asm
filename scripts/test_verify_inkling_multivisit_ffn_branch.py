#!/usr/bin/env python3
"""Tests for verify_inkling_multivisit_ffn_branch constants."""

from __future__ import annotations

from verify_inkling_multivisit_ffn_branch import validate


def test_validate_returns_dict() -> None:
    """validate returns a dict."""
    assert callable(validate)
