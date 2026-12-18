#!/usr/bin/env python3
"""Tests for benchmark_inkling_layer4_moe_scaling helpers."""

from __future__ import annotations

from benchmark_inkling_layer4_moe_scaling import parse_cpu_list


def test_parse_cpu_list_valid() -> None:
    """parse_cpu_list parses valid CPU lists."""
    result = parse_cpu_list("0,1,2,3")
    assert isinstance(result, list)
    assert len(result) == 4
    assert all(isinstance(cpu, int) for cpu in result)


def test_parse_cpu_list_empty() -> None:
    """parse_cpu_list raises ValueError for empty strings."""
    import pytest

    with pytest.raises(ValueError):
        parse_cpu_list("")
