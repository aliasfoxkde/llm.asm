#!/usr/bin/env python3
"""Tests for verify_inkling_token_embedding constants."""

from __future__ import annotations

import numpy as np
from verify_inkling_token_embedding import (
    EPSILON,
    INVENTORY_SHA256,
    MODEL_SHA256,
    NORM_SOURCE_REVISION,
    RAW_TRACE_SHA256,
    SLOTS,
    TOKEN_FIXTURE_SHA256,
    VOCABULARY,
    WIDTH,
)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_raw_trace_sha256_format() -> None:
    """RAW_TRACE_SHA256 is a valid hex string."""
    assert isinstance(RAW_TRACE_SHA256, str)
    assert len(RAW_TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RAW_TRACE_SHA256)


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


def test_norm_source_revision_format() -> None:
    """NORM_SOURCE_REVISION is a valid hex string."""
    assert isinstance(NORM_SOURCE_REVISION, str)
    assert len(NORM_SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in NORM_SOURCE_REVISION)


def test_width_value() -> None:
    """WIDTH is the expected integer."""
    assert isinstance(WIDTH, int)
    assert WIDTH == 2304


def test_vocabulary_value() -> None:
    """VOCABULARY is the expected integer."""
    assert isinstance(VOCABULARY, int)
    assert VOCABULARY == 201024


def test_epsilon_value() -> None:
    """EPSILON is the expected float."""
    assert isinstance(EPSILON, np.float32)
    assert EPSILON == np.float32(9.999999974752427e-7)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) > 0
    for slot in SLOTS:
        assert isinstance(slot, str)
