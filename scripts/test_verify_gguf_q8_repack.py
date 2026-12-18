#!/usr/bin/env python3
"""Tests for verify_gguf_q8_repack imports and verify function."""

from __future__ import annotations

import pytest
import verify_gguf_q8_repack
from verify_gguf_q8_repack import verify


def test_module_imports() -> None:
    """verify_gguf_q8_repack module can be imported."""
    assert hasattr(verify_gguf_q8_repack, "verify")
    assert hasattr(verify_gguf_q8_repack, "main")


def test_verify_rejects_missing_tensor() -> None:
    """verify raises ValueError when tensor is missing from inventory."""
    inventory: dict = {"tensors": []}
    with pytest.raises(ValueError, match="tensor is missing or not Q8_0"):
        verify(inventory, "missing_tensor", b"payload")


def test_verify_rejects_wrong_type_id() -> None:
    """verify raises ValueError when tensor type_id is not Q8_0."""
    inventory: dict = {
        "tensors": [
            {
                "name": "test_tensor",
                "type_id": 999,
                "shape": [32, 32],
            }
        ]
    }
    with pytest.raises(ValueError, match="tensor is missing or not Q8_0"):
        verify(inventory, "test_tensor", b"payload")
