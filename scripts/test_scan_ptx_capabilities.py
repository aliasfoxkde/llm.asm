#!/usr/bin/env python3
"""Tests for scan_ptx_capabilities constants and helper functions."""

from __future__ import annotations

from pathlib import Path

from scan_ptx_capabilities import FEATURES, GPU_ASM, PTX_FILES, ROOT, entries, host_names


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(GPU_ASM.parent))


def test_ptx_files_structure() -> None:
    """PTX_FILES is a tuple of Path objects."""
    assert isinstance(PTX_FILES, tuple)
    assert len(PTX_FILES) == 2
    for path in PTX_FILES:
        assert isinstance(path, type(GPU_ASM))


def test_features_structure() -> None:
    """FEATURES is a tuple of (name, regex) pairs."""
    assert isinstance(FEATURES, tuple)
    assert len(FEATURES) > 0
    for name, regex in FEATURES:
        assert isinstance(name, str)
        assert hasattr(regex, "search")


def test_entries_returns_empty_for_empty_file(tmp_path: Path) -> None:
    """entries returns empty list for file with no PTX entries."""
    ptx_file = tmp_path / "test.ptx"
    ptx_file.write_text(".version 7.0\n.target sm_70\n")
    result = entries(ptx_file)
    assert result == []


def test_host_names_extracts_dispatch_table() -> None:
    """host_names extracts symbol names from dispatch table."""
    text = """
fn_names:
    s_kernel1
    s_kernel2
section .bss
s_kernel1: db "kernel_one"
s_kernel2: db "kernel_two"
"""
    result = host_names(text)
    assert result == ["kernel_one", "kernel_two"]


def test_gpu_asm_path() -> None:
    """GPU_ASM is a Path object."""
    assert isinstance(GPU_ASM, type(ROOT / "test"))
