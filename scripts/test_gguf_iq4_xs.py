#!/usr/bin/env python3
"""Tests for gguf_iq4_xs constants."""

from __future__ import annotations

from gguf_iq4_xs import BLOCK_BYTES, QK_K


def test_qk_k_value() -> None:
    """QK_K is the expected integer."""
    assert isinstance(QK_K, int)
    assert QK_K == 256


def test_block_bytes_value() -> None:
    """BLOCK_BYTES is the expected integer."""
    assert isinstance(BLOCK_BYTES, int)
    assert BLOCK_BYTES == 136
