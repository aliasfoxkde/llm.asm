#!/usr/bin/env python3
"""Tests for bench_helpers shared utilities."""

from __future__ import annotations

import gzip
import hashlib
import struct
import tempfile
from pathlib import Path

from bench_helpers import capture_content_sha256, f32, sha256


def test_sha256_empty_file() -> None:
    """sha256 returns correct digest for empty file."""
    with tempfile.NamedTemporaryFile() as tmp:
        result = sha256(Path(tmp.name))
        expected = hashlib.sha256(b"").hexdigest()
        assert result == expected


def test_sha256_small_file() -> None:
    """sha256 returns correct digest for small file."""
    content = b"test content"
    with tempfile.NamedTemporaryFile() as tmp:
        tmp.write(content)
        tmp.flush()
        result = sha256(Path(tmp.name))
        expected = hashlib.sha256(content).hexdigest()
        assert result == expected


def test_sha256_large_file() -> None:
    """sha256 handles files larger than 1 MiB block size."""
    content = b"x" * (2 * (1 << 20))  # 2 MiB
    with tempfile.NamedTemporaryFile() as tmp:
        tmp.write(content)
        tmp.flush()
        result = sha256(Path(tmp.name))
        expected = hashlib.sha256(content).hexdigest()
        assert result == expected


def test_f32_roundtrip() -> None:
    """f32 rounds float to IEEE-754 single precision."""
    value = 3.141592653589793
    result = f32(value)
    expected = float(struct.unpack("<f", struct.pack("<f", value))[0])
    assert result == expected


def test_f32_precision_loss() -> None:
    """f32 loses precision for values exceeding float32 range."""
    value = 1.234567890123456789
    result = f32(value)
    # Result should be representable as float32
    assert result == float(struct.unpack("<f", struct.pack("<f", result))[0])


def test_f32_special_values() -> None:
    """f32 handles special float values."""
    assert f32(0.0) == 0.0
    assert f32(float("inf")) == float("inf")
    assert f32(float("-inf")) == float("-inf")
    assert f32(float("nan")) != f32(float("nan"))  # NaN != NaN


def test_capture_content_sha256_plain_file() -> None:
    """capture_content_sha256 handles plain (non-gzipped) files."""
    content = b"test capture content"
    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        tmp.write(content)
        tmp.flush()
        result = capture_content_sha256(Path(tmp.name))
        expected = hashlib.sha256(content).hexdigest()
        assert result == expected


def test_capture_content_sha256_gzipped_file() -> None:
    """capture_content_sha256 transparently decompresses .gz files."""
    content = b"test capture content"
    with tempfile.NamedTemporaryFile(suffix=".gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with gzip.open(tmp_path, "wb") as f:
            f.write(content)

        result = capture_content_sha256(tmp_path)
        expected = hashlib.sha256(content).hexdigest()
        assert result == expected
    finally:
        tmp_path.unlink(missing_ok=True)


def test_capture_content_sha256_large_gzipped_file() -> None:
    """capture_content_sha256 handles gzipped files larger than 1 MiB."""
    content = b"y" * (2 * (1 << 20))  # 2 MiB
    with tempfile.NamedTemporaryFile(suffix=".gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with gzip.open(tmp_path, "wb") as f:
            f.write(content)

        result = capture_content_sha256(tmp_path)
        expected = hashlib.sha256(content).hexdigest()
        assert result == expected
    finally:
        tmp_path.unlink(missing_ok=True)


def test_capture_content_sha256_empty_file() -> None:
    """capture_content_sha256 handles empty files."""
    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        result = capture_content_sha256(Path(tmp.name))
        expected = hashlib.sha256(b"").hexdigest()
        assert result == expected


def test_capture_content_sha256_empty_gzipped_file() -> None:
    """capture_content_sha256 handles empty gzipped files."""
    with tempfile.NamedTemporaryFile(suffix=".gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with gzip.open(tmp_path, "wb"):
            pass  # Write nothing

        result = capture_content_sha256(tmp_path)
        expected = hashlib.sha256(b"").hexdigest()
        assert result == expected
    finally:
        tmp_path.unlink(missing_ok=True)
