#!/usr/bin/env python3
"""Tests for verify_inkling_down_aggregate_convolution constants."""

from __future__ import annotations

from verify_inkling_down_aggregate_convolution import CAPTURED_FFN_OUT_TOLERANCE, CONV_TOLERANCE


def test_conv_tolerance_value() -> None:
    """CONV_TOLERANCE is the expected float."""
    assert isinstance(CONV_TOLERANCE, float)
    assert CONV_TOLERANCE == 1e-4


def test_captured_ffn_out_tolerance_value() -> None:
    """CAPTURED_FFN_OUT_TOLERANCE is the expected float."""
    assert isinstance(CAPTURED_FFN_OUT_TOLERANCE, float)
    assert CAPTURED_FFN_OUT_TOLERANCE == 0.005
