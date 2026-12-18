#!/usr/bin/env python3
"""Tests for verify_inkling_iq3_situ_iq4_down_composition constants."""

from __future__ import annotations

from verify_inkling_iq3_situ_iq4_down_composition import (
    DOWN_ATOL,
    GGML_IQ3_XXS,
    GGML_IQ4_NL,
    OUTPUT_WIDTH,
)


def test_output_width_value() -> None:
    """OUTPUT_WIDTH is the expected integer."""
    assert isinstance(OUTPUT_WIDTH, int)
    assert OUTPUT_WIDTH == 2304


def test_down_atol_value() -> None:
    """DOWN_ATOL is the expected float."""
    assert isinstance(DOWN_ATOL, float)
    assert DOWN_ATOL == 0.005


def test_ggml_type_ids() -> None:
    """GGML type IDs are the expected integers."""
    assert isinstance(GGML_IQ3_XXS, int)
    assert GGML_IQ3_XXS == 18
    assert isinstance(GGML_IQ4_NL, int)
    assert GGML_IQ4_NL == 20
