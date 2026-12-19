#!/usr/bin/env python3
"""Tests for verify_train_ref constants."""

from __future__ import annotations

from verify_train_ref import compute_lr_ref


def test_compute_lr_ref_warmup() -> None:
    """compute_lr_ref returns a float during warmup."""
    result = compute_lr_ref(step=0, total_steps=100, warmup_steps=10, max_lr=1e-3)
    assert isinstance(result, float)
    assert result > 0


def test_compute_lr_ref_decay() -> None:
    """compute_lr_ref returns a float after warmup."""
    result = compute_lr_ref(step=50, total_steps=100, warmup_steps=10, max_lr=1e-3)
    assert isinstance(result, float)
    assert result > 0
