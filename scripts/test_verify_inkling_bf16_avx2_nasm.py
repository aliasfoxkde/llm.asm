#!/usr/bin/env python3
"""Tests for verify_inkling_bf16_avx2_nasm imports."""

from __future__ import annotations

import verify_inkling_bf16_avx2_nasm


def test_module_imports() -> None:
    """verify_inkling_bf16_avx2_nasm module can be imported."""
    assert hasattr(verify_inkling_bf16_avx2_nasm, "check_tails")
    assert hasattr(verify_inkling_bf16_avx2_nasm, "main")
