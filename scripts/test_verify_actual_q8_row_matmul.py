#!/usr/bin/env python3
"""Tests for verify_actual_q8_row_matmul constants and verify function."""

from __future__ import annotations

import pytest
from verify_actual_q8_row_matmul import HARNESS, ROOT, verify


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(HARNESS.parent))


def test_harness_path() -> None:
    """HARNESS is a Path object."""
    assert isinstance(HARNESS, type(ROOT / "test"))


def test_verify_rejects_wrong_payload_length() -> None:
    """verify raises ValueError when payload length is wrong."""
    with pytest.raises(ValueError, match="source payload is not the pinned tensor"):
        verify("test_tensor", b"wrong_length")
