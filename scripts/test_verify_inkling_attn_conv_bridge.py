#!/usr/bin/env python3
"""Tests for verify_inkling_attn_conv_bridge constants and validate function."""

from __future__ import annotations

from pathlib import Path

import pytest
from verify_inkling_attn_conv_bridge import MODEL_SHA256, SLOTS, validate


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of integers."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, int)


def test_validate_rejects_wrong_state_ownership(tmp_path: Path) -> None:
    """validate raises ValueError when state-ownership evidence differs."""
    p215 = tmp_path / "p215.json"
    p215.write_text('{"model_sha256": "' + MODEL_SHA256 + '"}')
    p202 = tmp_path / "p202.json"
    p202.write_text('{"model_sha256": "' + MODEL_SHA256 + '"}')
    p203 = tmp_path / "p203.json"
    p203.write_text('{"model_sha256": "' + MODEL_SHA256 + '"}')
    with pytest.raises(ValueError, match=r"P1\.202/P1\.203 state-ownership evidence differs"):
        validate([], [], p215, p202, p203)
