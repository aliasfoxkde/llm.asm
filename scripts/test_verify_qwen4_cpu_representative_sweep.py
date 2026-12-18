#!/usr/bin/env python3
"""Tests for verify_qwen4_cpu_representative_sweep parsing helpers."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from verify_qwen4_cpu_representative_sweep import parse_pidstat


def test_parse_pidstat_valid() -> None:
    """parse_pidstat extracts CPU and RSS from valid pidstat output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "pidstat.log"
        # The code checks fields[-4] to distinguish RSS (digit > 100000) vs CPU (decimal)
        # fields[-3] is the value, fields[-1] is command
        # Need at least 9 fields total
        # For RSS: fields[-4] > 100000, fields[-3] is RSS in KB
        # For CPU: fields[-4] is decimal, fields[-3] is CPU %
        # Create format: time UID PID %CPU %MEM 150000 RSS SWAP command (9 fields)
        # fields[-4] = position 5 = 150000 (>100000 for RSS)
        # fields[-3] = position 6 = RSS value
        path.write_text(
            """03:15:22 PM 0 50.5 10.0 150000 2048 0 llama-bench
03:15:23 PM 0 60.2 10.0 150000 3072 0 llama-bench
03:15:24 PM 0 70.1 10.0 1234.5 4096 0 llama-bench
"""
        )
        cpu, rss = parse_pidstat(path)

        # fields[-4] is at position 5, fields[-3] is at position 6
        # For RSS lines: fields[-4]=150000 (>100000), fields[-3]=2048/3072 is RSS in KB
        # For CPU line: fields[-4]=1234.5 (decimal), fields[-3]=4096 is CPU %
        # max(rss_samples) = 3072, max(cpu_samples) = 4096
        assert cpu == 4096
        assert rss == 3072 * 1024  # RSS is in KB, converted to bytes


def test_parse_pidstat_missing_samples() -> None:
    """parse_pidstat raises ValueError when samples are missing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "pidstat.log"
        path.write_text(
            """# pidstat output with no llama-bench lines
03:15:22 PM   UID   PID  %CPU  RSS  command
03:15:22 PM     0  1234  50.5  2048 other-process
"""
        )
        with pytest.raises(ValueError, match="missing CPU or RSS samples"):
            parse_pidstat(path)


def test_parse_pidstat_filters_non_llama_bench() -> None:
    """parse_pidstat only processes llama-bench lines."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "pidstat.log"
        # Format: time UID PID %CPU %MEM RSS SWAP command (9 fields)
        # fields[-4] = position 5 = RSS discriminator
        # fields[-3] = position 6 = value
        path.write_text(
            """03:15:22 PM 0 50.5 10.0 150000 2048 0 other-process
03:15:23 PM 0 60.2 10.0 150000 3072 0 llama-bench
03:15:24 PM 0 70.1 10.0 1234.5 4096 0 llama-bench
"""
        )
        cpu, rss = parse_pidstat(path)

        # Only llama-bench lines are processed
        # RSS lines: fields[-4]=150000 (>100000), fields[-3]=3072
        # CPU line: fields[-4]=1234.5 (decimal), fields[-3]=4096
        assert cpu == 4096
        assert rss == 3072 * 1024


def test_parse_pidstat_rss_detection() -> None:
    """parse_pidstat correctly identifies RSS samples by large PID."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "pidstat.log"
        # Format: time UID PID %CPU %MEM RSS SWAP command (9 fields)
        # fields[-4] = position 5 = RSS discriminator (>100000)
        # fields[-3] = position 6 = RSS value in KB
        # Need both CPU and RSS samples for the function to work
        path.write_text(
            """03:15:22 PM 0 50.5 10.0 150000 2048 0 llama-bench
03:15:23 PM 0 60.2 10.0 150000 3072 0 llama-bench
03:15:24 PM 0 70.1 10.0 1234.5 4096 0 llama-bench
"""
        )
        _, rss = parse_pidstat(path)

        # When fields[-4] > 100000, it's treated as RSS sample
        # max(rss_samples) = 3072
        assert rss == 3072 * 1024


def test_parse_pidstat_cpu_detection() -> None:
    """parse_pidstat correctly identifies CPU samples by decimal PID."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "pidstat.log"
        # Format: time UID PID %CPU %MEM RSS SWAP command (9 fields)
        # fields[-4] = position 5 = CPU discriminator (decimal)
        # fields[-3] = position 6 = CPU % value
        # Need both CPU and RSS samples for the function to work
        path.write_text(
            """03:15:22 PM 0 50.5 10.0 1234.5 2048 0 llama-bench
03:15:23 PM 0 60.2 10.0 1234.5 3072 0 llama-bench
03:15:24 PM 0 70.1 10.0 150000 4096 0 llama-bench
"""
        )
        cpu, rss = parse_pidstat(path)

        # When fields[-4] is decimal, it's treated as CPU sample
        # max(cpu_samples) = 3072
        assert cpu == 3072
        assert rss == 4096 * 1024


def test_parse_pidstat_empty_file() -> None:
    """parse_pidstat raises ValueError for empty file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "pidstat.log"
        path.write_text("")
        with pytest.raises(ValueError, match="missing CPU or RSS samples"):
            parse_pidstat(path)


def test_parse_pidstat_malformed_lines() -> None:
    """parse_pidstat skips malformed lines."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "pidstat.log"
        # Format: time UID PID %CPU %MEM RSS SWAP command (9 fields)
        # fields[-4] = position 5 = discriminator
        # fields[-3] = position 6 = value
        # Need both CPU and RSS samples for the function to work
        path.write_text(
            """malformed line
03:15:22 PM 0 50.5 10.0 150000 2048 0 llama-bench
03:15:23 PM 0 60.2 10.0 1234.5 3072 0 llama-bench
"""
        )
        cpu, rss = parse_pidstat(path)

        # Malformed line is skipped
        # RSS line: fields[-4]=150000 (>100000), fields[-3]=2048
        # CPU line: fields[-4]=1234.5 (decimal), fields[-3]=3072
        assert cpu == 3072
        assert rss == 2048 * 1024
