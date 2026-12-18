#!/usr/bin/env python3
"""Tests for export_weights constants."""

from __future__ import annotations

from export_weights import (
    FIB_MULT,
    FLAG_FP16_SCALES,
    FLAG_QK_NORM,
    FLAG_TIED_EMB,
    HEADER_SIZE,
    HT_BITS,
    HT_MASK,
    HT_SIZE,
    MAGIC,
    TOK_HEADER_SIZE,
    VERSION_V1,
    VERSION_V2,
    VERSION_V3,
)


def test_magic_value() -> None:
    """MAGIC is the expected bytes."""
    assert isinstance(MAGIC, bytes)
    assert MAGIC == b"ASML"


def test_version_constants() -> None:
    """VERSION constants are positive integers."""
    assert isinstance(VERSION_V1, int) and VERSION_V1 > 0
    assert isinstance(VERSION_V2, int) and VERSION_V2 > 0
    assert isinstance(VERSION_V3, int) and VERSION_V3 > 0


def test_flag_constants() -> None:
    """FLAG constants are positive integers."""
    assert isinstance(FLAG_TIED_EMB, int) and FLAG_TIED_EMB > 0
    assert isinstance(FLAG_QK_NORM, int) and FLAG_QK_NORM > 0
    assert isinstance(FLAG_FP16_SCALES, int) and FLAG_FP16_SCALES > 0


def test_header_sizes() -> None:
    """HEADER_SIZE and TOK_HEADER_SIZE are positive integers."""
    assert isinstance(HEADER_SIZE, int) and HEADER_SIZE > 0
    assert isinstance(TOK_HEADER_SIZE, int) and TOK_HEADER_SIZE > 0


def test_hash_table_constants() -> None:
    """HT_BITS, HT_SIZE, HT_MASK are consistent."""
    assert isinstance(HT_BITS, int) and HT_BITS > 0
    assert isinstance(HT_SIZE, int) and HT_SIZE > 0
    assert isinstance(HT_MASK, int) and HT_MASK > 0
    assert HT_SIZE == 1 << HT_BITS
    assert HT_MASK == HT_SIZE - 1


def test_fib_mult_value() -> None:
    """FIB_MULT is the expected integer."""
    assert isinstance(FIB_MULT, int)
    assert FIB_MULT == 0x9E3779B97F4A7C15
