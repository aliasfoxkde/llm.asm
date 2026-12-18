#!/usr/bin/env python3
"""Tests for check_inkling_execution_contract structure."""

from __future__ import annotations

import check_inkling_execution_contract


def test_module_imports() -> None:
    """check_inkling_execution_contract module can be imported."""
    assert hasattr(check_inkling_execution_contract, "validate")
    assert hasattr(check_inkling_execution_contract, "main")
