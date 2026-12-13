#!/usr/bin/env python3
"""Shared helpers for benchmark/capture/audit scripts (P8.8).

Consolidates byte-identical helper logic that was duplicated across many
scripts. Per-task front ends stay thin; archived evidence and fixtures are
never modified.

Helpers:
    sha256(path)            -- streaming SHA-256 of a file (1 MiB blocks)
    f32(value)              -- round a float to IEEE-754 single precision
    capture_content_sha256  -- SHA-256 of a capture file, transparently
                               decompressing ``.gz`` (1 MiB blocks)
"""

from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path


def sha256(path: Path) -> str:
    """Streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def f32(value: float) -> float:
    """Round a Python float to IEEE-754 single precision."""
    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def capture_content_sha256(path: Path) -> str:
    """SHA-256 of a capture file's content, decompressing ``.gz`` transparently."""
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
