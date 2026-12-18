#!/usr/bin/env python3
"""Tests for qwen4_ple_trace imports and constants."""

from __future__ import annotations

import qwen4_ple_trace
from qwen4_ple_contract import PAGE_BYTES, ROW_BYTES, TENSOR_DATA_OFFSET


def test_module_imports() -> None:
    """qwen4_ple_trace module can be imported."""
    assert hasattr(qwen4_ple_trace, "main")


def test_contract_constants() -> None:
    """Contract constants are positive integers."""
    assert isinstance(PAGE_BYTES, int) and PAGE_BYTES > 0
    assert isinstance(ROW_BYTES, int) and ROW_BYTES > 0
    assert isinstance(TENSOR_DATA_OFFSET, int) and TENSOR_DATA_OFFSET >= 0
