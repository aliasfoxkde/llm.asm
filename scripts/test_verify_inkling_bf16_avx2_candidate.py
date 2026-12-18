#!/usr/bin/env python3
"""Tests for verify_inkling_bf16_avx2_candidate constants."""

from __future__ import annotations

from verify_inkling_bf16_avx2_candidate import ROOT


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(ROOT.parent))
