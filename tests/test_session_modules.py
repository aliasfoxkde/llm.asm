"""Tests for session modules."""

import pytest
from pathlib import Path
import sys
import tempfile

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from session.coordinator import SessionCoordinator
from session.state import SessionState
from session.ledger import EventLedger
from session.checkpoint import CheckpointManager


class TestSessionState:
    """Test SessionState."""

    def test_session_state_exists(self):
        """Test that SessionState enum exists."""
        assert SessionState is not None
        assert hasattr(SessionState, 'CREATED')
        assert hasattr(SessionState, 'READY')
        assert hasattr(SessionState, 'GENERATING')


class TestEventLedger:
    """Test EventLedger."""

    def test_ledger_initialization(self):
        """Test that ledger can be initialized."""
        ledger = EventLedger()
        assert ledger is not None

    def test_ledger_has_required_methods(self):
        """Test that ledger has required methods."""
        ledger = EventLedger()
        assert hasattr(ledger, 'append')


class TestCheckpointManager:
    """Test CheckpointManager."""

    def test_checkpoint_manager_initialization(self):
        """Test that checkpoint manager can be initialized."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(checkpoint_dir=tmpdir)
            assert manager is not None

    def test_checkpoint_manager_has_required_methods(self):
        """Test that checkpoint manager has required methods."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(checkpoint_dir=tmpdir)
            assert hasattr(manager, 'save')
            assert hasattr(manager, 'load')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
