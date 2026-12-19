#!/usr/bin/env python3
"""Tests for verify_inkling_loop_message_raw constants."""

from __future__ import annotations

from verify_inkling_loop_message_raw import (
    EPSILON,
    NORMALIZED_SHA256,
    RAW_SHA256,
    ROWS,
    SLOTS,
    STATES,
    WIDTH,
)


def test_raw_sha256_format() -> None:
    """RAW_SHA256 is a valid hex string."""
    assert isinstance(RAW_SHA256, str)
    assert len(RAW_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RAW_SHA256)


def test_normalized_sha256_format() -> None:
    """NORMALIZED_SHA256 is a valid hex string."""
    assert isinstance(NORMALIZED_SHA256, str)
    assert len(NORMALIZED_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in NORMALIZED_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) > 0
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_rows_value() -> None:
    """ROWS is the expected integer."""
    assert isinstance(ROWS, int)
    assert ROWS == 8


def test_states_value() -> None:
    """STATES is the expected integer."""
    assert isinstance(STATES, int)
    assert STATES == 2


def test_width_value() -> None:
    """WIDTH is the expected integer."""
    assert isinstance(WIDTH, int)
    assert WIDTH == 2304


def test_epsilon_value() -> None:
    """EPSILON is the expected float."""
    assert isinstance(EPSILON, float)
    assert EPSILON == 1e-6
