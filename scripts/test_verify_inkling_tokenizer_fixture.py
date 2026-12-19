#!/usr/bin/env python3
"""Tests for verify_inkling_tokenizer_fixture constants."""

from __future__ import annotations

from verify_inkling_tokenizer_fixture import GenerationBlockExtension


def test_generation_block_extension_tags() -> None:
    """GenerationBlockExtension.tags is the expected set."""
    assert isinstance(GenerationBlockExtension.tags, set)
    assert GenerationBlockExtension.tags == {"generation"}
