#!/usr/bin/env python3
"""Tests for verify_inkling_bf16_avx2_nasm imports and check_tails function."""

from __future__ import annotations

import pytest
import verify_inkling_bf16_avx2_nasm
from verify_inkling_bf16_avx2_nasm import check_tails


def test_module_imports() -> None:
    """verify_inkling_bf16_avx2_nasm module can be imported."""
    assert hasattr(verify_inkling_bf16_avx2_nasm, "check_tails")
    assert hasattr(verify_inkling_bf16_avx2_nasm, "main")


def test_check_tails_rejects_failing_kernel() -> None:
    """check_tails raises AssertionError when kernel fails."""

    def failing_kernel(*args):
        return 1

    def oracle(*args):
        return 0

    with pytest.raises(AssertionError, match="NASM AVX2 kernel failed"):
        check_tails(failing_kernel, oracle)
