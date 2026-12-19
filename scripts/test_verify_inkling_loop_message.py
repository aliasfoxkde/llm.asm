#!/usr/bin/env python3
"""Tests for verify_inkling_loop_message constants."""

from __future__ import annotations

from verify_inkling_loop_message import (
    SIDE_CAR_SHA256,
    SLOTS,
    STATE_COUNT,
    STATE_WIDTH,
    TOKEN_COUNT,
)


def test_side_car_sha256_format() -> None:
    """SIDE_CAR_SHA256 is a valid hex string."""
    assert isinstance(SIDE_CAR_SHA256, str)
    assert len(SIDE_CAR_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SIDE_CAR_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) > 0
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_state_width_value() -> None:
    """STATE_WIDTH is the expected integer."""
    assert isinstance(STATE_WIDTH, int)
    assert STATE_WIDTH == 2304


def test_state_count_value() -> None:
    """STATE_COUNT is the expected integer."""
    assert isinstance(STATE_COUNT, int)
    assert STATE_COUNT == 2


def test_token_count_value() -> None:
    """TOKEN_COUNT is the expected integer."""
    assert isinstance(TOKEN_COUNT, int)
    assert TOKEN_COUNT == 8
