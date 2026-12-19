#!/usr/bin/env python3
"""Tests for verify_inkling_situ_c_capture constants."""

from __future__ import annotations

from verify_inkling_situ_c_capture import (
    ATOL,
    BETA,
    GATE_WIDTH,
    LINEAR_BETA,
    MERGED_WIDTH,
    P240_SHA256,
    P244_SHA256,
)


def test_p244_sha256_format() -> None:
    """P244_SHA256 is a valid hex string."""
    assert isinstance(P244_SHA256, str)
    assert len(P244_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in P244_SHA256)


def test_p240_sha256_format() -> None:
    """P240_SHA256 is a valid hex string."""
    assert isinstance(P240_SHA256, str)
    assert len(P240_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in P240_SHA256)


def test_merged_width_value() -> None:
    """MERGED_WIDTH is the expected integer."""
    assert isinstance(MERGED_WIDTH, int)
    assert MERGED_WIDTH == 2304


def test_gate_width_value() -> None:
    """GATE_WIDTH is the expected integer."""
    assert isinstance(GATE_WIDTH, int)
    assert GATE_WIDTH == 1152


def test_beta_value() -> None:
    """BETA is the expected float."""
    assert isinstance(BETA, float)
    assert BETA == 4.0


def test_linear_beta_value() -> None:
    """LINEAR_BETA is the expected float."""
    assert isinstance(LINEAR_BETA, float)
    assert LINEAR_BETA == 25.0


def test_atol_value() -> None:
    """ATOL is the expected float."""
    assert isinstance(ATOL, float)
    assert ATOL == 2e-6
