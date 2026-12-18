#!/usr/bin/env python3
"""Tests for benchmark_deployment_baseline constants."""

from __future__ import annotations

from benchmark_deployment_baseline import DEPLOYMENT_CONFIGS


def test_deployment_configs_structure() -> None:
    """DEPLOYMENT_CONFIGS is a dict with expected structure."""
    assert isinstance(DEPLOYMENT_CONFIGS, dict)
    assert len(DEPLOYMENT_CONFIGS) > 0
    for mode, config in DEPLOYMENT_CONFIGS.items():
        assert isinstance(mode, str)
        assert isinstance(config, dict)
        assert len(config) > 0
