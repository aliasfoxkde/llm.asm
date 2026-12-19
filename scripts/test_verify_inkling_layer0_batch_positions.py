#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_batch_positions constants."""

from __future__ import annotations

import numpy as np
from verify_inkling_layer0_batch_positions import (
    MODEL_SHA256,
    PRIOR_TRACE_SHA256,
    REPLAY_CAPTURE_BINARY_SHA256,
    SOURCE_REVISION,
    values,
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


def test_prior_trace_sha256_format() -> None:
    """PRIOR_TRACE_SHA256 is a valid hex string."""
    assert isinstance(PRIOR_TRACE_SHA256, str)
    assert len(PRIOR_TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in PRIOR_TRACE_SHA256)


def test_replay_capture_binary_sha256_format() -> None:
    """REPLAY_CAPTURE_BINARY_SHA256 is a valid hex string."""
    assert isinstance(REPLAY_CAPTURE_BINARY_SHA256, str)
    assert len(REPLAY_CAPTURE_BINARY_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in REPLAY_CAPTURE_BINARY_SHA256)


def test_values_parses_hex_floats() -> None:
    """values parses comma-separated hex floats into float32 array."""
    result = values("0x1.0p+0,0x1.8p+0")
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    assert len(result) == 2
    assert result[0] == 1.0
    assert result[1] == 1.5
