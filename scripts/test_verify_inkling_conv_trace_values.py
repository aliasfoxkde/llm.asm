"""Test values function in verify_inkling_conv_trace."""

import sys

sys.path.insert(0, "scripts")
from verify_inkling_conv_trace import values


def test_values_basic():
    """Test values with a simple hex float list."""
    record = {"test_key": "0x1.0p0,0x2.0p0,0x3.0p0"}
    result = values(record, "test_key")
    assert isinstance(result, list)
    assert len(result) == 3
    assert result[0] == 1.0
    assert result[1] == 2.0
    assert result[2] == 3.0


def test_values_single():
    """Test values with a single value."""
    record = {"test_key": "0x1.8p1"}
    result = values(record, "test_key")
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0] == 3.0


def test_values_invalid_hex():
    """Test values with invalid hex data."""
    record = {"test_key": "invalid_hex"}
    try:
        values(record, "test_key")
        raise AssertionError("Should have raised ValueError")
    except ValueError as e:
        assert "contains invalid hexadecimal float data" in str(e)
