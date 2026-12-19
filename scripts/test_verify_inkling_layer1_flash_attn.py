#!/usr/bin/env python3
"""Tests for verify_inkling_layer1_flash_attn constants."""

from __future__ import annotations

from verify_inkling_layer1_flash_attn import SOURCE_FILE_SHA256


def test_source_file_sha256_format() -> None:
    """SOURCE_FILE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_FILE_SHA256, str)
    assert len(SOURCE_FILE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_FILE_SHA256)
