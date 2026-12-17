"""Unit tests for error handling."""

import sys
from pathlib import Path

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


class TestErrorHandling:
    """Test error handling functionality."""

    def test_session_errors_exist(self):
        """Test that session error types exist."""
        from session.types import GenerationError, InvalidStateError

        assert InvalidStateError is not None
        assert GenerationError is not None

    def test_error_messages_are_informative(self):
        """Test that error messages are informative."""
        from session.types import InvalidStateError

        error = InvalidStateError("test error")
        assert "test error" in str(error)

    def test_session_error_hierarchy(self):
        """Test that session errors share a common base."""
        from session.types import (
            CancelledError,
            GenerationError,
            InvalidStateError,
            SessionError,
            StaleRevisionError,
        )

        for cls in (CancelledError, GenerationError, InvalidStateError, StaleRevisionError):
            assert issubclass(cls, SessionError)


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
