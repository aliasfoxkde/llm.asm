#!/usr/bin/env python3
"""Tests for prepare_iq4_xs_benchmark_fixture constants and main function."""

from __future__ import annotations

from pathlib import Path

import pytest
from prepare_iq4_xs_benchmark_fixture import EXPECTED_WEIGHT_SHA256, main


def test_expected_weight_sha256_format() -> None:
    """EXPECTED_WEIGHT_SHA256 is a valid hex string."""
    assert isinstance(EXPECTED_WEIGHT_SHA256, str)
    assert len(EXPECTED_WEIGHT_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in EXPECTED_WEIGHT_SHA256)


def test_main_rejects_missing_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main raises error when capture file is missing."""
    capture = tmp_path / "capture.json"
    weights = tmp_path / "weights"
    weights.mkdir()
    out = tmp_path / "out.bin"
    monkeypatch.setattr(
        "sys.argv",
        ["prog", "--capture", str(capture), "--weights", str(weights), "--out", str(out)],
    )
    with pytest.raises(FileNotFoundError):
        main()


def test_main_rejects_wrong_weight_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main raises ValueError when weight hash differs from pinned."""
    capture = tmp_path / "capture.tsv"
    capture.write_text("format\tinkling-layer4-qkv-projection-v1\n")
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "q.bin").write_bytes(b"wrong hash")
    out = tmp_path / "out.bin"
    monkeypatch.setattr(
        "sys.argv",
        ["prog", "--capture", str(capture), "--weights", str(weights), "--out", str(out)],
    )
    with pytest.raises(ValueError, match="IQ4_XS Q weight hash differs"):
        main()
