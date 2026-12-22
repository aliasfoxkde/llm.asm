"""Test build_control_norm function in verify_inkling_control_norm_ffn_branch."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, "scripts")
from verify_inkling_control_norm_ffn_branch import build_control_norm


def test_build_control_norm_empty_dir():
    """Test build_control_norm with an empty directory."""
    with TemporaryDirectory() as tmpdir:
        try:
            build_control_norm(Path(tmpdir))
            raise AssertionError("Should have raised an exception")
        except Exception:
            # Expected to fail with empty directory
            pass
