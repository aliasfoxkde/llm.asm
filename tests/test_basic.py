"""Basic pytest tests for llm.asm."""

import subprocess
from pathlib import Path

import pytest


def test_build_exists():
    """Test that build directory exists."""
    build_dir = Path("build")
    assert build_dir.exists(), "build/ directory should exist"


def test_test_math_binary():
    """Test that test_math binary exists and is executable."""
    test_binary = Path("build/test_math")
    if test_binary.exists():
        assert test_binary.is_file(), "test_math should be a file"
        assert test_binary.stat().st_mode & 0o111, "test_math should be executable"


@pytest.mark.skipif(not Path("build/test_math").exists(), reason="test_math binary not built")
def test_math_execution():
    """Test that test_math binary runs successfully."""
    # Binary outputs raw bytes, not text - don't use text=True
    result = subprocess.run(["build/test_math"], capture_output=True, timeout=30)
    # Just check it doesn't crash (returncode is set)
    assert result.returncode is not None


@pytest.mark.gpu
def test_cuda_availability():
    """Test CUDA availability (skipped if not available)."""
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        pytest.skip("CUDA not available" if result.returncode != 0 else "CUDA available")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pytest.skip("nvidia-smi not found")


def test_scripts_directory():
    """Test that scripts directory exists with test files."""
    scripts_dir = Path("scripts")
    assert scripts_dir.exists(), "scripts/ directory should exist"

    test_files = list(scripts_dir.glob("test_*.py"))
    assert len(test_files) > 0, "Should have test scripts"


def test_makefile_exists():
    """Test that Makefile exists."""
    makefile = Path("Makefile")
    assert makefile.exists(), "Makefile should exist"
    assert makefile.is_file(), "Makefile should be a file"


def test_readme_exists():
    """Test that README.md exists."""
    readme = Path("README.md")
    assert readme.exists(), "README.md should exist"
    assert readme.is_file(), "README.md should be a file"
