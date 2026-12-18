#!/usr/bin/env python3
"""Tests for ppl_hf_eval SHA256 helper."""

from __future__ import annotations

import tempfile
from pathlib import Path

from ppl_hf_eval import sha256


def test_sha256_empty_file() -> None:
    """sha256 computes correct hash for empty file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "empty.txt"
        path.write_bytes(b"")
        result = sha256(path)
        # SHA256 of empty string
        assert result == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_sha256_simple_content() -> None:
    """sha256 computes correct hash for simple content."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.txt"
        path.write_text("hello")
        result = sha256(path)
        # SHA256 of "hello"
        assert result == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_sha256_binary_content() -> None:
    """sha256 computes correct hash for binary content."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "binary.bin"
        path.write_bytes(b"\x00\x01\x02\x03")
        result = sha256(path)
        # SHA256 of bytes 0x00 0x01 0x02 0x03
        assert result == "054edec1d0211f624fed0cbca9d4f9400b0e491c43742af2c5b0abebf0c990d8"


def test_sha256_large_file() -> None:
    """sha256 handles large files correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "large.bin"
        # Create a 2MB file (larger than the 1MB chunk size)
        path.write_bytes(b"x" * (2 * 1024 * 1024))
        result = sha256(path)
        # SHA256 of 2MB of 'x' characters
        assert len(result) == 64
        assert result.isalnum()


def test_sha256_deterministic() -> None:
    """sha256 produces same hash for same content."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.txt"
        path.write_text("test content")
        result1 = sha256(path)
        result2 = sha256(path)
        assert result1 == result2


def test_sha256_different_content() -> None:
    """sha256 produces different hashes for different content."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path1 = Path(tmpdir) / "file1.txt"
        path2 = Path(tmpdir) / "file2.txt"
        path1.write_text("content1")
        path2.write_text("content2")
        result1 = sha256(path1)
        result2 = sha256(path2)
        assert result1 != result2
