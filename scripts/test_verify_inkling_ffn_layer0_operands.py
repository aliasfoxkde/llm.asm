#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_layer0_operands constants and validate function."""

from __future__ import annotations

from pathlib import Path

import pytest
from verify_inkling_ffn_layer0_operands import (
    ELEMENTS,
    EXPECTED_ROLES,
    MODEL_SHA256,
    ORACLE_SHA256,
    SLOTS,
    SOURCE_REVISION,
    validate,
)


def test_validate_rejects_missing_model(tmp_path: Path) -> None:
    """validate raises FileNotFoundError when model does not exist."""
    root = tmp_path / "root"
    root.mkdir()
    model = tmp_path / "nonexistent.gguf"
    trace = tmp_path / "trace.tsv"
    trace.write_text("format\tinkling-ffn-layer0-raw-operands-v1\n")
    oracle = tmp_path / "oracle.tsv"
    oracle.write_text("format\tinkling-ffn-layer0-raw-operands-v1\n")
    with pytest.raises(FileNotFoundError):
        validate(root, model, trace, oracle)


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


def test_oracle_sha256_format() -> None:
    """ORACLE_SHA256 is a valid hex string."""
    assert isinstance(ORACLE_SHA256, str)
    assert len(ORACLE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in ORACLE_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 2
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_elements_value() -> None:
    """ELEMENTS is the expected integer."""
    assert isinstance(ELEMENTS, int)
    assert ELEMENTS == 2304 * 8


def test_expected_roles_structure() -> None:
    """EXPECTED_ROLES is a dict."""
    assert isinstance(EXPECTED_ROLES, dict)
    assert len(EXPECTED_ROLES) > 0
