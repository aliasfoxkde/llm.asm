#!/usr/bin/env python3
"""Tests for run_mmlu_pro_cpu_pilot constants."""

from __future__ import annotations

import pytest
from run_mmlu_pro_cpu_pilot import (
    ARM_IDS,
    DATASET_SHA256,
    SOURCE_REVISION,
    cap_probe_passes,
    grammar_for_option_count,
    mcnemar_exact,
    parse_answer,
    percentile,
    prediction_is_available,
    prompt_for,
    wilson_interval,
)


def test_dataset_sha256_format() -> None:
    """DATASET_SHA256 is a valid hex string."""
    assert isinstance(DATASET_SHA256, str)
    assert len(DATASET_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in DATASET_SHA256)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid hex string."""
    assert isinstance(SOURCE_REVISION, str)
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_arm_ids_structure() -> None:
    """ARM_IDS is a tuple of strings."""
    assert isinstance(ARM_IDS, tuple)
    assert len(ARM_IDS) == 3
    for arm_id in ARM_IDS:
        assert isinstance(arm_id, str)
        assert len(arm_id) > 0


def test_prompt_for_formats_question() -> None:
    """prompt_for formats question with options."""
    item = {"question": "What is 2+2?", "options": ["A", "B", "C", "D"]}
    result = prompt_for(item)
    assert "Question: What is 2+2?" in result
    assert "A. A" in result
    assert "D. D" in result


def test_grammar_for_option_count_valid() -> None:
    """grammar_for_option_count generates valid grammar."""
    assert grammar_for_option_count(4) == "root ::= [A-D]"
    assert grammar_for_option_count(10) == "root ::= [A-J]"


def test_grammar_for_option_count_invalid() -> None:
    """grammar_for_option_count raises ValueError for invalid counts."""
    with pytest.raises(ValueError, match="between 4 and 10"):
        grammar_for_option_count(3)
    with pytest.raises(ValueError, match="between 4 and 10"):
        grammar_for_option_count(11)


def test_prediction_is_available() -> None:
    """prediction_is_available checks prediction validity."""
    assert prediction_is_available("A", 4) is True
    assert prediction_is_available("D", 4) is True
    assert prediction_is_available("E", 4) is False
    assert prediction_is_available(None, 4) is False


def test_cap_probe_passes() -> None:
    """cap_probe_passes checks probe validity."""
    assert cap_probe_passes({"valid": True, "finish_reason": "stop"}) is True
    assert cap_probe_passes({"valid": False, "finish_reason": "stop"}) is False
    assert cap_probe_passes({"valid": True, "finish_reason": "length"}) is False


def test_parse_answer() -> None:
    """parse_answer extracts option letter."""
    assert parse_answer("A") == "A"
    assert parse_answer("  B  ") == "B"
    assert parse_answer("The answer is A") is None
    assert parse_answer("E") == "E"  # parse_answer extracts any single letter


def test_wilson_interval() -> None:
    """wilson_interval computes confidence interval."""
    low, high = wilson_interval(5, 10)
    assert 0.0 <= low <= high <= 1.0
    assert low < 0.5 < high  # 5/10 should have interval around 0.5


def test_wilson_interval_zero_total() -> None:
    """wilson_interval handles zero total."""
    assert wilson_interval(0, 0) == [0.0, 0.0]


def test_mcnemar_exact() -> None:
    """mcnemar_exact computes p-value."""
    assert mcnemar_exact(0, 0) == 1.0
    assert 0.0 <= mcnemar_exact(5, 3) <= 1.0


def test_percentile() -> None:
    """percentile computes correct percentile."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 0.5) == 3.0
    assert percentile(values, 1.0) == 5.0
    assert percentile([], 0.5) is None
