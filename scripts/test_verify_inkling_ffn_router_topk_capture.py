#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_router_topk_capture constants."""

from __future__ import annotations

from verify_inkling_ffn_router_topk_capture import (
    EXPERTS,
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOP_K,
)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid hex string."""
    assert isinstance(SOURCE_REVISION, str)
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_dimension_constants() -> None:
    """Dimension constants are positive integers."""
    assert isinstance(EXPERTS, int) and EXPERTS > 0
    assert isinstance(TOP_K, int) and TOP_K > 0
