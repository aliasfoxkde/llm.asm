#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_moe_aggregate_capture constants."""

from __future__ import annotations

from verify_inkling_ffn_moe_aggregate_capture import (
    CONV_TRACE_HASHES,
    EMBEDDING,
    EXPERTS,
    POST_CONV_VALUES,
    SLOTS,
    TOP_K,
    WEIGHT_SCALE,
)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_dimension_constants() -> None:
    """Dimension constants are positive integers."""
    assert isinstance(EMBEDDING, int) and EMBEDDING > 0
    assert isinstance(EXPERTS, int) and EXPERTS > 0
    assert isinstance(TOP_K, int) and TOP_K > 0
    assert isinstance(POST_CONV_VALUES, int) and POST_CONV_VALUES > 0


def test_weight_scale_value() -> None:
    """WEIGHT_SCALE is the expected float."""
    assert isinstance(WEIGHT_SCALE, float)
    assert WEIGHT_SCALE == 8.0


def test_conv_trace_hashes_structure() -> None:
    """CONV_TRACE_HASHES is a tuple of valid hex strings."""
    assert isinstance(CONV_TRACE_HASHES, tuple)
    assert len(CONV_TRACE_HASHES) == 3
    for sha in CONV_TRACE_HASHES:
        assert isinstance(sha, str)
        assert len(sha) == 64
        assert all(c in "0123456789abcdef" for c in sha)
