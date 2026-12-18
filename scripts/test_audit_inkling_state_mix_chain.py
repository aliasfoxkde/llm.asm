#!/usr/bin/env python3
"""Tests for audit_inkling_state_mix_chain constants."""

from __future__ import annotations

from audit_inkling_state_mix_chain import EMBEDDING, STATES, TOKENS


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
