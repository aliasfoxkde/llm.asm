#!/usr/bin/env python3
"""Tests for verify_inkling_layer4_moe_ffn_project constants."""

from __future__ import annotations

from verify_inkling_layer4_moe_ffn_project import (
    EXPERT_COUNT,
    GATE_WIDTH,
    ROUTE_COUNT,
    TOKEN_COUNT,
    TOP_K,
    UPSTREAM_TOLERANCE,
)


def test_token_count_value() -> None:
    """TOKEN_COUNT is the expected integer."""
    assert isinstance(TOKEN_COUNT, int)
    assert TOKEN_COUNT == 8


def test_top_k_value() -> None:
    """TOP_K is the expected integer."""
    assert isinstance(TOP_K, int)
    assert TOP_K == 8


def test_expert_count_value() -> None:
    """EXPERT_COUNT is the expected integer."""
    assert isinstance(EXPERT_COUNT, int)
    assert EXPERT_COUNT == 128


def test_route_count_value() -> None:
    """ROUTE_COUNT is the expected integer."""
    assert isinstance(ROUTE_COUNT, int)
    assert ROUTE_COUNT == TOKEN_COUNT * TOP_K


def test_gate_width_value() -> None:
    """GATE_WIDTH is the expected integer."""
    assert isinstance(GATE_WIDTH, int)
    assert GATE_WIDTH > 0


def test_upstream_tolerance_value() -> None:
    """UPSTREAM_TOLERANCE is the expected float."""
    assert isinstance(UPSTREAM_TOLERANCE, float)
    assert UPSTREAM_TOLERANCE == 1e-3
