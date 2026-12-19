#!/usr/bin/env python3
"""Tests for verify_os constants and parse_os_output function."""

from __future__ import annotations

from verify_os import MODEL_DEFAULT, OS_ELF, PHASE1_BIN, parse_os_output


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


def test_parse_os_output_extracts_markers() -> None:
    """parse_os_output extracts SMP, boot, prefill, decode markers."""
    raw = b"""SMP: 16/32 x86-64 cores online
[asm-llm-os] boot: ready 123.45 ms | boot->1st-tok 234.56 ms
[asm-llm-os] prefill: 8 tok in 10.0 ms (800.0 tok/s)
[asm-llm-os] decode: 16 tok in 20.0 ms (800.0 tok/s, cores=16) ctx=100/200
PROMPT_TOKENS:8
GEN_TOKENS:16
"""
    result = parse_os_output(raw)
    assert result["smp_online"] == 16
    assert result["smp_total"] == 32
    assert result["boot_ready_ms"] == 123.45
    assert result["boot_ttft_ms"] == 234.56
    assert result["prefill_tok"] == 8
    assert result["prefill_ms"] == 10.0
    assert result["prefill_tps"] == 800.0
    assert result["decode_tok"] == 16
    assert result["decode_ms"] == 20.0
    assert result["decode_tps"] == 800.0
    assert result["cores"] == 16
    assert result["ctx_used"] == 100
    assert result["ctx_max"] == 200
    assert result["prompt_tokens"] == "8"
    assert result["gen_tokens"] == "16"


def test_parse_os_output_handles_missing_markers() -> None:
    """parse_os_output returns defaults when markers are missing."""
    raw = b"no markers here"
    result = parse_os_output(raw)
    assert result["smp_online"] == 0
    assert result["smp_total"] == 0
    assert result["boot_ready_ms"] == 0.0
    assert result["prefill_tok"] == 0
    assert result["decode_tok"] == 0
    assert result["prompt_tokens"] == ""
    assert result["gen_tokens"] == ""
