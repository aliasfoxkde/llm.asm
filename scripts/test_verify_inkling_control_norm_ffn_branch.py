#!/usr/bin/env python3
"""Tests for verify_inkling_control_norm_ffn_branch constants."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from verify_inkling_control_norm_ffn_branch import (
    CONTROL_TRACE_SHA256,
    CONTROLLER_PROJECTION_SHA256,
    ELEMENTS,
    EPSILON,
    FFN_RESIDUAL_SHA256,
    LAYER0_RAW_OPERANDS_SHA256,
    LAYER1_RAW_OPERANDS_SHA256,
    LAYER2_RAW_OPERANDS_SHA256,
    LAYER3_RAW_OPERANDS_SHA256,
    LAYER4_RAW_OPERANDS_SHA256,
    LAYER5_RAW_OPERANDS_SHA256,
    LOOP_MESSAGE_RAW_SHA256,
    LOOP_MESSAGE_SHA256,
    MAIN_FFN_MIX_RAW_SHA256,
    RMS_TRACE_SHA256,
    WEIGHT_TRACE_SHA256,
    build_control_norm,
    ptr,
)


def test_sha256_constants() -> None:
    """All SHA256 constants are valid hex strings."""
    for sha in (
        CONTROL_TRACE_SHA256,
        RMS_TRACE_SHA256,
        WEIGHT_TRACE_SHA256,
        CONTROLLER_PROJECTION_SHA256,
        LOOP_MESSAGE_SHA256,
        LOOP_MESSAGE_RAW_SHA256,
        MAIN_FFN_MIX_RAW_SHA256,
        LAYER5_RAW_OPERANDS_SHA256,
        LAYER4_RAW_OPERANDS_SHA256,
        LAYER3_RAW_OPERANDS_SHA256,
        LAYER2_RAW_OPERANDS_SHA256,
        LAYER1_RAW_OPERANDS_SHA256,
        LAYER0_RAW_OPERANDS_SHA256,
        FFN_RESIDUAL_SHA256,
    ):
        assert isinstance(sha, str)
        assert len(sha) == 64
        assert all(c in "0123456789abcdef" for c in sha)


def test_elements_value() -> None:
    """ELEMENTS is the expected integer."""
    assert isinstance(ELEMENTS, int)
    assert ELEMENTS == 2304 * 8


def test_epsilon_value() -> None:
    """EPSILON is the expected float."""
    assert isinstance(EPSILON, float)
    assert EPSILON == 1e-6


def test_ptr_returns_ctypes_pointer() -> None:
    """ptr returns a ctypes pointer to float array data."""
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = ptr(arr)
    assert result is not None
    # Verify it's a ctypes pointer type
    assert hasattr(result, "_obj") or hasattr(result, "contents")


def test_build_control_norm_returns_cdll() -> None:
    """build_control_norm returns a ctypes.CDLL instance."""
    import ctypes

    with TemporaryDirectory() as tmpdir:
        result = build_control_norm(Path(tmpdir))
        assert isinstance(result, ctypes.CDLL)
