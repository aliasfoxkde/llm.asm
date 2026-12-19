#!/usr/bin/env python3
"""Tests for verify_inkling_layer4_iq2_xxs_gate_up constants."""

from __future__ import annotations

from verify_inkling_layer4_iq2_xxs_gate_up import (
    BLOCK_BYTES,
    EXPERT_BYTES,
    EXPERT_COUNT,
    F64_TOLERANCE,
    INPUT_WIDTH,
    MAGIC,
    MODEL_SHA256,
    OUTPUT_WIDTH,
    PROJECT_UPSTREAM_TOLERANCE,
    Q8_BLOCK_BYTES,
    ROW_BYTES,
    SOURCE_REVISION,
    TOKEN_COUNT,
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


def test_magic_value() -> None:
    """MAGIC is the expected integer."""
    assert isinstance(MAGIC, int)
    assert MAGIC == 0x32514949


def test_dimensions() -> None:
    """Dimension constants are the expected integers."""
    assert isinstance(INPUT_WIDTH, int) and INPUT_WIDTH == 2304
    assert isinstance(OUTPUT_WIDTH, int) and OUTPUT_WIDTH == 2304
    assert isinstance(EXPERT_COUNT, int) and EXPERT_COUNT == 128
    assert isinstance(TOP_K, int) and TOP_K == 8
    assert isinstance(TOKEN_COUNT, int) and TOKEN_COUNT == 8


def test_block_sizes() -> None:
    """Block size constants are the expected integers."""
    assert isinstance(BLOCK_BYTES, int) and BLOCK_BYTES == 66
    assert isinstance(Q8_BLOCK_BYTES, int) and Q8_BLOCK_BYTES == 292


def test_derived_sizes() -> None:
    """Derived size constants are the expected integers."""
    assert isinstance(ROW_BYTES, int) and ROW_BYTES == INPUT_WIDTH // 256 * BLOCK_BYTES
    assert isinstance(EXPERT_BYTES, int) and EXPERT_BYTES == OUTPUT_WIDTH * ROW_BYTES


def test_tolerances() -> None:
    """Tolerance constants are the expected floats."""
    assert isinstance(PROJECT_UPSTREAM_TOLERANCE, float) and PROJECT_UPSTREAM_TOLERANCE == 5e-4
    assert isinstance(F64_TOLERANCE, float) and F64_TOLERANCE == 5e-4
