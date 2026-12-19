#!/usr/bin/env python3
"""Tests for audit_inkling_layer0_relative_projection constants and audit function."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from audit_inkling_layer0_relative_projection import (
    INVENTORY_SHA256,
    MODEL_SHA256,
    SOURCE_REVISION,
    SOURCE_SHA256,
    TENSORS,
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


def test_source_sha256_format() -> None:
    """SOURCE_SHA256 is a valid hex string."""
    assert len(SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_SHA256)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_inventory_sha256_format() -> None:
    """INVENTORY_SHA256 is a valid hex string."""
    assert len(INVENTORY_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in INVENTORY_SHA256)


def test_tensors_structure() -> None:
    """TENSORS is a dict with expected structure."""
    assert isinstance(TENSORS, dict)
    assert len(TENSORS) == 3
    for name, expected in TENSORS.items():
        assert isinstance(name, str)
        assert isinstance(expected, dict)
        assert "shape" in expected
        assert "type_id" in expected
        assert "type_name" in expected
        assert "byte_size" in expected
        assert isinstance(expected["shape"], list)
        assert isinstance(expected["type_id"], int)
        assert isinstance(expected["type_name"], str)
        assert isinstance(expected["byte_size"], int)
