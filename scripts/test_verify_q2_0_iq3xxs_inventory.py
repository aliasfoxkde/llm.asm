#!/usr/bin/env python3
"""Tests for verify_q2_0_iq3xxs_inventory constants."""

from __future__ import annotations

from pathlib import Path

from verify_q2_0_iq3xxs_inventory import (
    ARTIFACTS,
    CHUNK_BYTES,
    FILE,
    REVISION,
    ROOT,
    URL,
)


def test_revision_format() -> None:
    """REVISION is a valid hex string."""
    assert isinstance(REVISION, str)
    assert len(REVISION) == 40
    assert all(c in "0123456789abcdef" for c in REVISION)


def test_artifacts_structure() -> None:
    """ARTIFACTS is a dict."""
    assert isinstance(ARTIFACTS, dict)
    assert len(ARTIFACTS) > 0


def test_file_value() -> None:
    """FILE is the expected string."""
    assert isinstance(FILE, str)
    assert FILE == "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"


def test_url_format() -> None:
    """URL is a valid URL string."""
    assert isinstance(URL, str)
    assert URL.startswith("https://")


def test_chunk_bytes_value() -> None:
    """CHUNK_BYTES is the expected integer."""
    assert isinstance(CHUNK_BYTES, int)
    assert CHUNK_BYTES == 3 * 1024 * 1024


def test_root_path() -> None:
    """ROOT is a Path."""
    assert isinstance(ROOT, Path)
