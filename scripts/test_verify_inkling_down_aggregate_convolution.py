#!/usr/bin/env python3
"""Tests for verify_inkling_down_aggregate_convolution constants and validate function."""

from __future__ import annotations

from pathlib import Path

import pytest
from verify_inkling_down_aggregate_convolution import (
    CAPTURED_FFN_OUT_TOLERANCE,
    CONV_TOLERANCE,
    validate,
)


def test_conv_tolerance_value() -> None:
    """CONV_TOLERANCE is the expected float."""
    assert isinstance(CONV_TOLERANCE, float)
    assert CONV_TOLERANCE == 1e-4


def test_captured_ffn_out_tolerance_value() -> None:
    """CAPTURED_FFN_OUT_TOLERANCE is the expected float."""
    assert isinstance(CAPTURED_FFN_OUT_TOLERANCE, float)
    assert CAPTURED_FFN_OUT_TOLERANCE == 0.005


def test_validate_rejects_missing_traces(tmp_path: Path) -> None:
    """validate raises error when trace files are missing."""
    model = tmp_path / "model.gguf"
    conv_lib = tmp_path / "conv.so"
    gate_trace = tmp_path / "gate.tsv"
    situ_trace = tmp_path / "situ.tsv"
    down_trace = tmp_path / "down.tsv"
    aggregate_trace = tmp_path / "aggregate.tsv"
    topk_trace = tmp_path / "topk.tsv"
    conv_traces = [tmp_path / f"conv{i}.tsv" for i in range(3)]
    with pytest.raises(FileNotFoundError):
        validate(
            model,
            conv_lib,
            gate_trace,
            situ_trace,
            down_trace,
            aggregate_trace,
            topk_trace,
            conv_traces,
        )
