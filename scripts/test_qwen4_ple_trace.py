#!/usr/bin/env python3
"""Tests for qwen4_ple_trace imports, constants, and main function."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import qwen4_ple_trace
from qwen4_ple_contract import PAGE_BYTES, ROW_BYTES, TENSOR_DATA_OFFSET
from qwen4_ple_trace import main


def test_module_imports() -> None:
    """qwen4_ple_trace module can be imported."""
    assert hasattr(qwen4_ple_trace, "main")


def test_contract_constants() -> None:
    """Contract constants are positive integers."""
    assert isinstance(PAGE_BYTES, int) and PAGE_BYTES > 0
    assert isinstance(ROW_BYTES, int) and ROW_BYTES > 0
    assert isinstance(TENSOR_DATA_OFFSET, int) and TENSOR_DATA_OFFSET >= 0


def test_main_rejects_empty_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main errors when tokenized.tokens is empty."""
    input_file = tmp_path / "input.json"
    input_file.write_text(json.dumps({"tokenized": {"tokens": []}, "rendered_prompt": "test"}))
    output = tmp_path / "output.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            str(input_file),
            str(output),
            "--model-sha256",
            "a" * 64,
            "--llama-commit",
            "abc123",
            "--runtime-sha256",
            "b" * 64,
        ],
    )
    with pytest.raises(SystemExit):
        main()


def test_main_processes_valid_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main processes valid input and writes output."""
    input_file = tmp_path / "input.json"
    input_file.write_text(
        json.dumps(
            {
                "tokenized": {"tokens": [{"id": 1}, {"id": 2}]},
                "rendered_prompt": "test prompt",
            }
        )
    )
    output = tmp_path / "output.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            str(input_file),
            str(output),
            "--model-sha256",
            "a" * 64,
            "--llama-commit",
            "abc123",
            "--runtime-sha256",
            "b" * 64,
        ],
    )
    result = main()
    assert result == 0
    assert output.exists()
    data = json.loads(output.read_text())
    assert data["format"] == "qwen4-ple-prefill-row-trace-v1"
    assert data["trace"]["token_count"] == 2
