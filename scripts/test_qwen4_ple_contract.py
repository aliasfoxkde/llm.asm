#!/usr/bin/env python3
"""Tests for qwen4_ple_contract reference row computation."""

from __future__ import annotations

import pytest
from qwen4_ple_contract import (
    OFFSETS,
    VOCAB_SIZES,
    build_access_trace,
    reference_rows,
)


def test_reference_rows_valid_context() -> None:
    """reference_rows computes rows for valid 3-token context."""
    context = (100, 200, 300)
    result = reference_rows(context)

    # Should return 16 rows (2 ngram sizes * 8 heads each)
    assert len(result) == 16
    assert all(isinstance(row, int) for row in result)


def test_reference_rows_wrong_context_length() -> None:
    """reference_rows rejects context with wrong length."""
    with pytest.raises(ValueError, match="Qwen4 PLE context must contain exactly three tokens"):
        reference_rows((100, 200))

    with pytest.raises(ValueError, match="Qwen4 PLE context must contain exactly three tokens"):
        reference_rows((100, 200, 300, 400))


def test_reference_rows_deterministic() -> None:
    """reference_rows produces same rows for same context."""
    context = (100, 200, 300)
    result1 = reference_rows(context)
    result2 = reference_rows(context)
    assert result1 == result2


def test_reference_rows_different_context() -> None:
    """reference_rows produces different rows for different context."""
    context1 = (100, 200, 300)
    context2 = (400, 500, 600)
    result1 = reference_rows(context1)
    result2 = reference_rows(context2)
    assert result1 != result2


def test_reference_rows_row_bounds() -> None:
    """reference_rows returns rows within valid bounds."""
    context = (100, 200, 300)
    result = reference_rows(context)

    # All rows should be non-negative
    assert all(row >= 0 for row in result)

    # Rows should be within reasonable bounds (offset + vocab_size)
    max_offset = max(OFFSETS)
    max_vocab = max(VOCAB_SIZES)
    assert all(row < max_offset + max_vocab for row in result)


def test_build_access_trace_empty() -> None:
    """build_access_trace handles empty token list."""
    result = build_access_trace([])
    assert isinstance(result, list)
    assert len(result) == 0


def test_build_access_trace_single_token() -> None:
    """build_access_trace handles single token."""
    result = build_access_trace([100])
    assert isinstance(result, list)
    assert len(result) > 0


def test_build_access_trace_multiple_tokens() -> None:
    """build_access_trace handles multiple tokens."""
    result = build_access_trace([100, 200, 300, 400])
    assert isinstance(result, list)
    assert len(result) > 0


def test_build_access_trace_structure() -> None:
    """build_access_trace returns properly structured traces."""
    result = build_access_trace([100, 200, 300])

    for trace in result:
        assert isinstance(trace, dict)
        assert "token_id" in trace
        assert "rows" in trace
        assert isinstance(trace["token_id"], int)
        assert isinstance(trace["rows"], list)
