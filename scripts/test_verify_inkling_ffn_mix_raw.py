#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_mix_raw constants and ptr function."""

from __future__ import annotations

import ctypes

import numpy as np
from verify_inkling_ffn_mix_raw import (
    EPSILON,
    RAW_SHA256,
    ROWS,
    SLOTS,
    STATES,
    TRACE_SHA256,
    WIDTH,
    ptr,
)


def test_ptr_returns_ctypes_pointer() -> None:
    """ptr returns a ctypes pointer to float32 array data."""
    values = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = ptr(values)
    assert isinstance(result, ctypes.POINTER(ctypes.c_float))
    assert result[0] == 1.0
    assert result[1] == 2.0
    assert result[2] == 3.0


def test_raw_sha256_format() -> None:
    """RAW_SHA256 is a valid hex string."""
    assert isinstance(RAW_SHA256, str)
    assert len(RAW_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RAW_SHA256)


def test_trace_sha256_format() -> None:
    """TRACE_SHA256 is a valid hex string."""
    assert isinstance(TRACE_SHA256, str)
    assert len(TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in TRACE_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 2
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_dimension_constants() -> None:
    """Dimension constants are positive integers."""
    assert isinstance(ROWS, int) and ROWS > 0
    assert isinstance(STATES, int) and STATES > 0
    assert isinstance(WIDTH, int) and WIDTH > 0


def test_epsilon_value() -> None:
    """EPSILON is the expected float."""
    assert isinstance(EPSILON, float)
    assert EPSILON == 1e-6
