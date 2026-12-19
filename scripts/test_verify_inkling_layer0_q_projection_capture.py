#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_q_projection_capture constants."""

from __future__ import annotations

from verify_inkling_layer0_q_projection_capture import (
    INVENTORY_SHA256,
    MODEL_SHA256,
    RAW_TRACE_SHA256,
    SOURCE_REVISION,
    TOKEN_FIXTURE_SHA256,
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


def test_token_fixture_sha256_format() -> None:
    """TOKEN_FIXTURE_SHA256 is a valid hex string."""
    assert isinstance(TOKEN_FIXTURE_SHA256, str)
    assert len(TOKEN_FIXTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in TOKEN_FIXTURE_SHA256)


def test_inventory_sha256_format() -> None:
    """INVENTORY_SHA256 is a valid hex string."""
    assert isinstance(INVENTORY_SHA256, str)
    assert len(INVENTORY_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in INVENTORY_SHA256)


def test_raw_trace_sha256_format() -> None:
    """RAW_TRACE_SHA256 is a valid hex string."""
    assert isinstance(RAW_TRACE_SHA256, str)
    assert len(RAW_TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RAW_TRACE_SHA256)
