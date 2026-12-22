"""Test parse_os_output function in verify_os."""

import sys

sys.path.insert(0, "scripts")
from verify_os import parse_os_output


def test_parse_os_output_basic():
    """Test parse_os_output with simple text."""
    test_bytes = b"Hello World\n"
    result = parse_os_output(test_bytes)
    assert isinstance(result, dict)
    assert result["raw"] == "Hello World\n"
    assert result["text"] == "Hello World"
    assert result["prompt_tokens"] == ""
    assert result["gen_tokens"] == ""
    assert result["smp_online"] == 0
    assert result["smp_total"] == 0


def test_parse_os_output_with_metrics():
    """Test parse_os_output with metrics."""
    test_bytes = b"""SMP: 2/4 x86-64 cores online
PROMPT_TOKENS:10
GEN_TOKENS:20
"""
    result = parse_os_output(test_bytes)
    assert isinstance(result, dict)
    assert result["prompt_tokens"] == "10"
    assert result["gen_tokens"] == "20"
    assert result["smp_online"] == 2
    assert result["smp_total"] == 4
