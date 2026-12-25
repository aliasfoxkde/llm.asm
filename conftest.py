"""Shared pytest fixtures for llm.asm tests.

This module provides common fixtures used across the test suite to reduce
duplication and ensure consistent test setup.
"""

import shutil
import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Provide a temporary directory that is cleaned up after the test."""
    temp_dir = Path(tempfile.mkdtemp(prefix="llm_asm_test_"))
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def repo_root() -> Path:
    """Provide the repository root directory."""
    return Path(__file__).parent.parent


@pytest.fixture
def scripts_dir(repo_root: Path) -> Path:
    """Provide the scripts directory."""
    return repo_root / "scripts"


@pytest.fixture
def session_dir(scripts_dir: Path) -> Path:
    """Provide the session module directory."""
    return scripts_dir / "session"


@pytest.fixture
def mock_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear environment variables that might affect tests."""
    # Clear common env vars that could interfere with tests
    env_vars_to_clear = [
        "LLM_ASM_MODEL",
        "LLM_ASM_CONFIG",
        "LLM_ASM_DEBUG",
        "HF_TOKEN",
        "OPENAI_API_KEY",
    ]
    for var in env_vars_to_clear:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def sample_model_path(temp_dir: Path) -> Path:
    """Provide a path to a sample model file (doesn't create it)."""
    return temp_dir / "sample_model.asmbin"


@pytest.fixture
def sample_config_path(temp_dir: Path) -> Path:
    """Provide a path to a sample config file (doesn't create it)."""
    return temp_dir / "sample_config.json"


@pytest.fixture
def capture_output() -> Generator[dict[str, str], None, None]:
    """Capture stdout and stderr for testing."""
    import io
    import sys

    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()

    old_stdout = sys.stdout
    old_stderr = sys.stderr

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture

    result = {"stdout": "", "stderr": ""}

    yield result

    sys.stdout = old_stdout
    sys.stderr = old_stderr

    result["stdout"] = stdout_capture.getvalue()
    result["stderr"] = stderr_capture.getvalue()


@pytest.fixture
def skip_if_no_gpu() -> None:
    """Skip test if no GPU is available."""
    try:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("No GPU available")
    except ImportError:
        pytest.skip("PyTorch not available")


@pytest.fixture
def skip_if_no_kvm() -> None:
    """Skip test if KVM is not available."""
    kvm_path = Path("/dev/kvm")
    if not kvm_path.exists():
        pytest.skip("KVM not available")


@pytest.fixture
def timeout_decorator():
    """Provide a timeout decorator for tests that might hang."""
    import signal

    class TimeoutException(Exception):
        pass

    def timeout_handler(signum, frame):
        raise TimeoutException("Test timed out")

    def decorator(timeout_seconds: int):
        def decorator_func(func):
            def wrapper(*args, **kwargs):
                old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(timeout_seconds)
                try:
                    return func(*args, **kwargs)
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_handler)

            return wrapper

        return decorator_func

    return decorator


@pytest.fixture
def parametrize_with_defaults():
    """Provide a parametrization decorator with default values."""

    def decorator(param_name: str, default_value, *values):
        all_values = [default_value, *values]
        return pytest.mark.parametrize(param_name, all_values)

    return decorator
