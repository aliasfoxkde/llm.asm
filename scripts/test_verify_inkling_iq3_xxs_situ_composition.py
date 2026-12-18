#!/usr/bin/env python3
"""Tests for verify_inkling_iq3_xxs_situ_composition constants."""

from __future__ import annotations

from verify_inkling_iq3_xxs_situ_composition import (
    BETA,
    EXPERTS,
    GATE_WIDTH,
    INPUT_WIDTH,
    LINEAR_BETA,
    P240_SHA256,
    P244_SHA256,
    PROJECTION_ATOL,
    SITU_ATOL,
    TOP_K,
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


def test_dimension_constants() -> None:
    """Dimension constants are positive integers."""
    assert isinstance(INPUT_WIDTH, int) and INPUT_WIDTH > 0
    assert isinstance(GATE_WIDTH, int) and GATE_WIDTH > 0
    assert isinstance(EXPERTS, int) and EXPERTS > 0
    assert isinstance(TOP_K, int) and TOP_K > 0


def test_beta_values() -> None:
    """BETA and LINEAR_BETA are the expected floats."""
    assert isinstance(BETA, float)
    assert BETA == 4.0
    assert isinstance(LINEAR_BETA, float)
    assert LINEAR_BETA == 25.0


def test_tolerance_values() -> None:
    """PROJECTION_ATOL and SITU_ATOL are the expected floats."""
    assert isinstance(PROJECTION_ATOL, float)
    assert PROJECTION_ATOL == 1e-5
    assert isinstance(SITU_ATOL, float)
    assert SITU_ATOL == 2e-6
