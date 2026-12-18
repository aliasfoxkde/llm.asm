#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_conv_composition imports."""

from __future__ import annotations

import verify_inkling_ffn_conv_composition


def test_module_imports() -> None:
    """verify_inkling_ffn_conv_composition module can be imported."""
    assert hasattr(verify_inkling_ffn_conv_composition, "validate_ffn_output")
    assert hasattr(verify_inkling_ffn_conv_composition, "validate")
    assert hasattr(verify_inkling_ffn_conv_composition, "main")
