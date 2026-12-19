#!/usr/bin/env python3
"""Tests for audit_inkling_state_mix_chain constants and run function."""

from __future__ import annotations

from pathlib import Path

import pytest
from audit_inkling_state_mix_chain import EMBEDDING, STATES, TOKENS, run


def test_run_rejects_missing_trace(tmp_path: Path) -> None:
    """run raises FileNotFoundError when trace does not exist."""
    trace = tmp_path / "nonexistent.json"
    norm_trace = tmp_path / "norm.json"
    weight_trace = tmp_path / "weight.json"
    with pytest.raises(FileNotFoundError):
        run(trace, norm_trace, weight_trace)


def test_embedding_value() -> None:
    """EMBEDDING is the expected integer."""
    assert isinstance(EMBEDDING, int)
    assert EMBEDDING > 0


def test_states_value() -> None:
    """STATES is the expected integer."""
    assert isinstance(STATES, int)
    assert STATES > 0


def test_tokens_value() -> None:
    """TOKENS is the expected integer."""
    assert isinstance(TOKENS, int)
    assert TOKENS > 0
