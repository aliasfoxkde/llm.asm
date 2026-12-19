#!/usr/bin/env python3
"""Tests for audit_inkling_ffn_layer5_state_source constants and audit function."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from audit_inkling_ffn_layer5_state_source import (
    FFN_INPUT_SHA256,
    INVENTORY_SHA256,
    MODEL_SHA256,
    RAW_MAIN_SHA256,
    RESIDUAL_SHA256,
    SOURCE_REVISION,
    audit,
)


def test_audit_rejects_missing_upstream(tmp_path: Path) -> None:
    """audit raises subprocess error when upstream does not exist."""
    upstream = tmp_path / "nonexistent"
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        audit(upstream, evidence)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid git revision string."""
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_raw_main_sha256_format() -> None:
    """RAW_MAIN_SHA256 is a valid hex string."""
    assert len(RAW_MAIN_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RAW_MAIN_SHA256)


def test_residual_sha256_format() -> None:
    """RESIDUAL_SHA256 is a valid hex string."""
    assert len(RESIDUAL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RESIDUAL_SHA256)


def test_ffn_input_sha256_format() -> None:
    """FFN_INPUT_SHA256 is a valid hex string."""
    assert len(FFN_INPUT_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in FFN_INPUT_SHA256)


def test_inventory_sha256_format() -> None:
    """INVENTORY_SHA256 is a valid hex string."""
    assert len(INVENTORY_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in INVENTORY_SHA256)
