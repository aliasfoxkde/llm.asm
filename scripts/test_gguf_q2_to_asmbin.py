#!/usr/bin/env python3
"""Tests for gguf_q2_to_asmbin constants."""

from __future__ import annotations

from gguf_q2_to_asmbin import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_IQ1_S,
    GGML_IQ2_S,
    GGML_IQ2_XS,
    GGML_IQ2_XXS,
    GGML_IQ3_S,
    GGML_IQ3_XXS,
    GGML_IQ4_NL,
    GGML_IQ4_XS,
    GGML_PQ2_0,
    GGML_Q2_0,
    GGML_Q4_K,
    GGML_Q5_K,
    GGML_Q6_K,
    GGML_Q8_0,
)


def test_ggml_type_constants() -> None:
    """GGML type constants are positive integers."""
    assert isinstance(GGML_F32, int) and GGML_F32 >= 0
    assert isinstance(GGML_F16, int) and GGML_F16 >= 0
    assert isinstance(GGML_BF16, int) and GGML_BF16 >= 0
    assert isinstance(GGML_Q8_0, int) and GGML_Q8_0 >= 0
    assert isinstance(GGML_IQ4_NL, int) and GGML_IQ4_NL >= 0
    assert isinstance(GGML_Q4_K, int) and GGML_Q4_K >= 0
    assert isinstance(GGML_Q5_K, int) and GGML_Q5_K >= 0
    assert isinstance(GGML_Q6_K, int) and GGML_Q6_K >= 0
    assert isinstance(GGML_IQ3_S, int) and GGML_IQ3_S >= 0
    assert isinstance(GGML_IQ3_XXS, int) and GGML_IQ3_XXS >= 0
    assert isinstance(GGML_IQ2_XXS, int) and GGML_IQ2_XXS >= 0
    assert isinstance(GGML_IQ2_XS, int) and GGML_IQ2_XS >= 0
    assert isinstance(GGML_IQ1_S, int) and GGML_IQ1_S >= 0
    assert isinstance(GGML_IQ2_S, int) and GGML_IQ2_S >= 0
    assert isinstance(GGML_IQ4_XS, int) and GGML_IQ4_XS >= 0
    assert isinstance(GGML_Q2_0, int) and GGML_Q2_0 >= 0
    assert isinstance(GGML_PQ2_0, int) and GGML_PQ2_0 >= 0
