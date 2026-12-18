#!/usr/bin/env python3
"""Tests for summarize_iq4_xs_benchmark imports and main function."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import summarize_iq4_xs_benchmark
from summarize_iq4_xs_benchmark import main


def test_module_imports() -> None:
    """summarize_iq4_xs_benchmark module can be imported."""
    assert hasattr(summarize_iq4_xs_benchmark, "main")


def test_main_rejects_wrong_sample_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main raises ValueError when sample count is not exactly 11."""
    raw = tmp_path / "raw.tsv"
    raw.write_text("rep\torder\tvariant\tduration_ns\toutput_rows\tchecksum\n")
    for i in range(10):
        raw.write_text(f"{i}\t0\tscalar\t1000\t3072\t1.0\n", encoding="utf-8")
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["prog", "--raw", str(raw), "--out", str(out)])
    with pytest.raises(ValueError, match="expected exactly eleven samples"):
        main()


def test_main_processes_valid_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main processes valid input and writes output."""
    raw = tmp_path / "raw.tsv"
    lines = ["rep\torder\tvariant\tduration_ns\toutput_rows\tchecksum"]
    for i in range(11):
        lines.append(f"{i}\t0\tscalar\t1000\t3072\t1.0")
        lines.append(f"{i}\t0\tsse41\t500\t3072\t1.0")
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["prog", "--raw", str(raw), "--out", str(out)])
    result = main()
    assert result == 0
    assert out.exists()
    data = json.loads(out.read_text())
    assert data["rows"] == 3072
    assert data["width"] == 2304
    assert len(data["scalar"]["samples_ns"]) == 11
    assert len(data["sse41"]["samples_ns"]) == 11
