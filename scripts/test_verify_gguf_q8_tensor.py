#!/usr/bin/env python3
"""Tests for verify_gguf_q8_tensor imports."""

from __future__ import annotations

import verify_gguf_q8_tensor


def test_module_imports() -> None:
    """verify_gguf_q8_tensor module can be imported."""
    assert hasattr(verify_gguf_q8_tensor, "verify")
    assert hasattr(verify_gguf_q8_tensor, "main")
