#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_control_norm_bridge constants."""

from __future__ import annotations

from verify_inkling_ffn_control_norm_bridge import GRAPH_SLOTS, MODEL_SHA256, SHAPE, SOURCE_REVISION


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


def test_graph_slots_structure() -> None:
    """GRAPH_SLOTS is a tuple of integers."""
    assert isinstance(GRAPH_SLOTS, tuple)
    assert len(GRAPH_SLOTS) == 3
    for slot in GRAPH_SLOTS:
        assert isinstance(slot, int)


def test_shape_value() -> None:
    """SHAPE is the expected string."""
    assert isinstance(SHAPE, str)
    assert SHAPE == "2304,8,1,1"
