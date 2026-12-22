"""Test ptr function in verify_inkling_control_norm_ffn_branch."""

import sys

import numpy as np

sys.path.insert(0, "scripts")
from verify_inkling_control_norm_ffn_branch import ptr


def test_ptr_basic():
    """Test ptr with a simple float32 array."""
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = ptr(arr)
    assert result is not None
    assert hasattr(result, "contents")


def test_ptr_empty():
    """Test ptr with an empty array."""
    arr = np.array([], dtype=np.float32)
    result = ptr(arr)
    assert result is not None
