#!/usr/bin/env python3
"""Tests for run_mmlu_pro_cpu_pilot constants."""

from __future__ import annotations

from run_mmlu_pro_cpu_pilot import ARM_IDS, DATASET_SHA256, SOURCE_REVISION


def test_dataset_sha256_format() -> None:
    """DATASET_SHA256 is a valid hex string."""
    assert isinstance(DATASET_SHA256, str)
    assert len(DATASET_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in DATASET_SHA256)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid hex string."""
    assert isinstance(SOURCE_REVISION, str)
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_arm_ids_structure() -> None:
    """ARM_IDS is a tuple of strings."""
    assert isinstance(ARM_IDS, tuple)
    assert len(ARM_IDS) == 3
    for arm_id in ARM_IDS:
        assert isinstance(arm_id, str)
        assert len(arm_id) > 0
