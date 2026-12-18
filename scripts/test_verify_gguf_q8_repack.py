#!/usr/bin/env python3
"""Tests for verify_gguf_q8_repack imports."""

from __future__ import annotations

import verify_gguf_q8_repack


def test_module_imports() -> None:
    """verify_gguf_q8_repack module can be imported."""
    assert hasattr(verify_gguf_q8_repack, "verify")
    assert hasattr(verify_gguf_q8_repack, "main")
