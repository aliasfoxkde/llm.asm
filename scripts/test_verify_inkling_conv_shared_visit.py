#!/usr/bin/env python3
"""Tests for verify_inkling_conv_shared_visit constants."""

from __future__ import annotations

from verify_inkling_conv_shared_visit import INVENTORY, MODEL_SHA256, ROOT, SENTINEL


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(ROOT.parent))


def test_inventory_path() -> None:
    """INVENTORY is a Path object."""
    assert isinstance(INVENTORY, type(ROOT / "test"))


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_sentinel_value() -> None:
    """SENTINEL is the expected float."""
    assert isinstance(SENTINEL, float)
    assert SENTINEL == 123.25
