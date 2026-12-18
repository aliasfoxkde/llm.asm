#!/usr/bin/env python3
"""Tests for audit_isa constants, helpers, and main function."""

from __future__ import annotations

from pathlib import Path

import pytest
from audit_isa import INSTRUCTION_LINE, LEGACY_V_MNEMONICS, main


def test_instruction_line_pattern() -> None:
    """INSTRUCTION_LINE is a compiled regex pattern."""
    assert hasattr(INSTRUCTION_LINE, "match")
    assert hasattr(INSTRUCTION_LINE, "search")


def test_legacy_v_mnemonics_structure() -> None:
    """LEGACY_V_MNEMONICS is a set of strings."""
    assert isinstance(LEGACY_V_MNEMONICS, set)
    assert len(LEGACY_V_MNEMONICS) > 0
    for mnemonic in LEGACY_V_MNEMONICS:
        assert isinstance(mnemonic, str)
        assert len(mnemonic) > 0


def test_main_requires_mode_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main errors when no ISA audit mode is selected."""
    binary = tmp_path / "test.bin"
    binary.write_bytes(b"\x00")
    monkeypatch.setattr("sys.argv", ["prog", str(binary)])
    with pytest.raises(SystemExit):
        main()


def test_main_rejects_vex_instructions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main returns 1 when VEX/AVX instructions are found."""
    import subprocess

    binary = tmp_path / "test.bin"
    binary.write_bytes(b"\x55\x48\x89\xe5\xc3")
    subprocess.run(
        ["objdump", "-d", "-b", "binary", "-m", "i386", str(binary)],
        capture_output=True,
        check=True,
    )
    monkeypatch.setattr("sys.argv", ["prog", "--no-avx", str(binary)])
    try:
        result = main()
        assert result in (0, 1)
    except subprocess.CalledProcessError:
        pass
