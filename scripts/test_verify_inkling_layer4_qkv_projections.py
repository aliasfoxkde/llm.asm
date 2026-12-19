#!/usr/bin/env python3
"""Tests for verify_inkling_layer4_qkv_projections constants."""

from __future__ import annotations

from verify_inkling_layer4_qkv_projections import (
    MODEL_SHA256,
    PROJECTIONS,
    Q8_K_BYTES,
    SOURCE_REVISION,
    TOKENS,
    WEIGHT_PAYLOAD_SHA256,
    WIDTH,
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


def test_projections_structure() -> None:
    """PROJECTIONS is a dict."""
    assert isinstance(PROJECTIONS, dict)
    assert len(PROJECTIONS) > 0


def test_width_value() -> None:
    """WIDTH is the expected integer."""
    assert isinstance(WIDTH, int)
    assert WIDTH == 2304


def test_tokens_value() -> None:
    """TOKENS is the expected integer."""
    assert isinstance(TOKENS, int)
    assert TOKENS == 8


def test_q8_k_bytes_value() -> None:
    """Q8_K_BYTES is the expected integer."""
    assert isinstance(Q8_K_BYTES, int)
    assert Q8_K_BYTES == 9 * 292


def test_weight_payload_sha256_structure() -> None:
    """WEIGHT_PAYLOAD_SHA256 is a dict."""
    assert isinstance(WEIGHT_PAYLOAD_SHA256, dict)
    assert len(WEIGHT_PAYLOAD_SHA256) > 0
