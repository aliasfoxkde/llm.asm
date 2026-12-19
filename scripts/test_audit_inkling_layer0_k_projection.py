#!/usr/bin/env python3
"""Tests for audit_inkling_layer0_k_projection constants and audit function."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from audit_inkling_layer0_k_projection import (
    INVENTORY_SHA256,
    MODEL_SHA256,
    SOURCE_REVISION,
    SOURCE_SHA256,
    TENSOR,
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


def test_tensor_structure() -> None:
    """TENSOR is a dict with expected structure."""
    assert isinstance(TENSOR, dict)
    assert "name" in TENSOR
    assert "shape" in TENSOR
    assert "type_id" in TENSOR
    assert "type_name" in TENSOR
    assert "offset" in TENSOR
    assert "byte_size" in TENSOR
    assert TENSOR["name"] == "blk.0.attn_k.weight"
    assert TENSOR["shape"] == [2304, 1024]
    assert TENSOR["type_id"] == 13
    assert TENSOR["type_name"] == "Q5_K"
    assert isinstance(TENSOR["offset"], int)
    assert isinstance(TENSOR["byte_size"], int)
