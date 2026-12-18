#!/usr/bin/env python3
"""Tests for bench_cpu_compare helpers."""

from __future__ import annotations

import argparse
import pathlib

import pytest
from bench_cpu_compare import candidate


def test_candidate_valid() -> None:
    """candidate parses valid NAME=PATH strings."""
    name, path = candidate("test=/path/to/model")
    assert name == "test"
    assert isinstance(path, pathlib.Path)


def test_candidate_missing_equals() -> None:
    """candidate raises ArgumentTypeError for strings without equals."""
    with pytest.raises(argparse.ArgumentTypeError):
        candidate("invalid")


def test_candidate_empty_name() -> None:
    """candidate raises ArgumentTypeError for empty name."""
    with pytest.raises(argparse.ArgumentTypeError):
        candidate("=/path")


def test_candidate_empty_path() -> None:
    """candidate raises ArgumentTypeError for empty path."""
    with pytest.raises(argparse.ArgumentTypeError):
        candidate("name=")
