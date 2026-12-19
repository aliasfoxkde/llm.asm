#!/usr/bin/env python3
"""Tests for prepare_inkling_layer4_moe_bench constants and write_exact function."""

from __future__ import annotations

import io

import pytest
from prepare_inkling_layer4_moe_bench import (
    DOWN_INPUT_WIDTH,
    DOWN_OUTPUT_WIDTH,
    GATE_INPUT_WIDTH,
    GATE_OUTPUT_WIDTH,
    IQ2_EXPERT_BYTES,
    IQ4_EXPERT_BYTES,
    MAGIC,
    TOKEN_COUNT,
    TOP_K,
    write_exact,
)


def test_write_exact_writes_payload() -> None:
    """write_exact writes payload and returns None."""
    stream = io.BytesIO()
    payload = b"test payload"
    result = write_exact(stream, payload)
    assert result is None
    assert stream.getvalue() == payload


def test_write_exact_raises_on_short_write() -> None:
    """write_exact raises OSError when write is short."""

    class ShortWriteStream:
        def write(self, payload):
            return len(payload) - 1

    with pytest.raises(OSError, match="short write"):
        write_exact(ShortWriteStream(), b"payload")


def test_token_count_value() -> None:
    """TOKEN_COUNT is the expected integer."""
    assert isinstance(TOKEN_COUNT, int)
    assert TOKEN_COUNT == 8


def test_top_k_value() -> None:
    """TOP_K is the expected integer."""
    assert isinstance(TOP_K, int)
    assert TOP_K == 8


def test_width_constants() -> None:
    """Width constants are positive integers."""
    assert isinstance(GATE_INPUT_WIDTH, int) and GATE_INPUT_WIDTH > 0
    assert isinstance(GATE_OUTPUT_WIDTH, int) and GATE_OUTPUT_WIDTH > 0
    assert isinstance(DOWN_INPUT_WIDTH, int) and DOWN_INPUT_WIDTH > 0
    assert isinstance(DOWN_OUTPUT_WIDTH, int) and DOWN_OUTPUT_WIDTH > 0


def test_expert_bytes_constants() -> None:
    """Expert byte constants are positive integers."""
    assert isinstance(IQ2_EXPERT_BYTES, int) and IQ2_EXPERT_BYTES > 0
    assert isinstance(IQ4_EXPERT_BYTES, int) and IQ4_EXPERT_BYTES > 0


def test_magic_value() -> None:
    """MAGIC is the expected bytes."""
    assert isinstance(MAGIC, bytes)
    assert MAGIC == b"P1B43601"
