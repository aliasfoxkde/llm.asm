#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_flash_attn constants."""

from __future__ import annotations

from verify_inkling_layer0_flash_attn import CONTRACTS, SOURCE_FILE_SHA256


def test_source_file_sha256_format() -> None:
    """SOURCE_FILE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_FILE_SHA256, str)
    assert len(SOURCE_FILE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_FILE_SHA256)


def test_contracts_structure() -> None:
    """CONTRACTS is a dict with expected keys."""
    assert isinstance(CONTRACTS, dict)
    assert len(CONTRACTS) > 0
    for key, value in CONTRACTS.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)
        assert len(value) == 2
        dtype, shape = value
        assert isinstance(dtype, str)
        assert isinstance(shape, tuple)
