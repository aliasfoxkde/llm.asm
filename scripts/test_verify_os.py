#!/usr/bin/env python3
"""Tests for verify_os constants."""

from __future__ import annotations

from verify_os import MODEL_DEFAULT, OS_ELF, PHASE1_BIN


def test_model_default_value() -> None:
    """MODEL_DEFAULT is the expected string."""
    assert isinstance(MODEL_DEFAULT, str)
    assert MODEL_DEFAULT == "models/qwen3-0.6b-q8_0.asmbin"


def test_phase1_bin_value() -> None:
    """PHASE1_BIN is the expected string."""
    assert isinstance(PHASE1_BIN, str)
    assert PHASE1_BIN == "./build/asm-llm"


def test_os_elf_value() -> None:
    """OS_ELF is the expected string."""
    assert isinstance(OS_ELF, str)
    assert OS_ELF == "./build/asm-llm-os.elf"
