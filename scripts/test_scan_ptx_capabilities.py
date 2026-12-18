#!/usr/bin/env python3
"""Tests for scan_ptx_capabilities constants."""

from __future__ import annotations

from scan_ptx_capabilities import FEATURES, GPU_ASM, PTX_FILES, ROOT


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(GPU_ASM.parent))


def test_ptx_files_structure() -> None:
    """PTX_FILES is a tuple of Path objects."""
    assert isinstance(PTX_FILES, tuple)
    assert len(PTX_FILES) == 2
    for path in PTX_FILES:
        assert isinstance(path, type(GPU_ASM))


def test_gpu_asm_path() -> None:
    """GPU_ASM is a Path object."""
    assert isinstance(GPU_ASM, type(ROOT / "test"))


def test_features_structure() -> None:
    """FEATURES is a tuple of (name, pattern) pairs."""
    assert isinstance(FEATURES, tuple)
    assert len(FEATURES) > 0
    for name, pattern in FEATURES:
        assert isinstance(name, str)
        assert len(name) > 0
        assert hasattr(pattern, "search")
