#!/usr/bin/env python3
"""Tests for verify_gguf_q8_tensor imports and verify function."""

from __future__ import annotations

from pathlib import Path

import pytest
import verify_gguf_q8_tensor
from verify_gguf_q8_tensor import verify


def test_module_imports() -> None:
    """verify_gguf_q8_tensor module can be imported."""
    assert hasattr(verify_gguf_q8_tensor, "verify")
    assert hasattr(verify_gguf_q8_tensor, "main")


def test_verify_rejects_missing_tensor() -> None:
    """verify raises ValueError when tensor is missing from inventory."""
    inventory: dict = {"tensors": []}
    oracle = Path("/nonexistent/oracle.c")
    with pytest.raises(ValueError, match="tensor is missing or is not GGML Q8_0"):
        verify(inventory, "missing_tensor", b"payload", oracle)


def test_verify_rejects_wrong_type_id() -> None:
    """verify raises ValueError when tensor type_id is not Q8_0."""
    inventory: dict = {
        "tensors": [
            {
                "name": "test_tensor",
                "type_id": 999,
                "shape": [32, 32],
                "byte_size": 1088,
            }
        ]
    }
    oracle = Path("/nonexistent/oracle.c")
    with pytest.raises(ValueError, match="tensor is missing or is not GGML Q8_0"):
        verify(inventory, "test_tensor", b"payload", oracle)
