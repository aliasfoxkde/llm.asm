#!/usr/bin/env python3
"""Tests for summarize_iq4_xs_benchmark imports."""

from __future__ import annotations

import summarize_iq4_xs_benchmark


def test_module_imports() -> None:
    """summarize_iq4_xs_benchmark module can be imported."""
    assert hasattr(summarize_iq4_xs_benchmark, "main")
