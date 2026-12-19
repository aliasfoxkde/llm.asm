#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_residual_operator constants and validate function."""

from __future__ import annotations

from pathlib import Path

import pytest
from verify_inkling_ffn_residual_operator import (
    ELEMENTS,
    MODEL_SHA256,
    RAW_TRACE_SHA256,
    RESIDUAL_TRACE_SHA256,
    SLOTS,
    SOURCE_REVISION,
    validate,
)


def test_validate_rejects_missing_evidence(tmp_path: Path) -> None:
    """validate raises FileNotFoundError when evidence does not exist."""
    root = tmp_path / "root"
    root.mkdir()
    evidence = tmp_path / "nonexistent"
    with pytest.raises(FileNotFoundError):
        validate(root, evidence)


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


def test_raw_trace_sha256_format() -> None:
    """RAW_TRACE_SHA256 is a valid hex string."""
    assert isinstance(RAW_TRACE_SHA256, str)
    assert len(RAW_TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RAW_TRACE_SHA256)


def test_residual_trace_sha256_format() -> None:
    """RESIDUAL_TRACE_SHA256 is a valid hex string."""
    assert isinstance(RESIDUAL_TRACE_SHA256, str)
    assert len(RESIDUAL_TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RESIDUAL_TRACE_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of integers."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 2
    for slot in SLOTS:
        assert isinstance(slot, int)


def test_elements_value() -> None:
    """ELEMENTS is the expected integer."""
    assert isinstance(ELEMENTS, int)
    assert ELEMENTS == 2304 * 8
