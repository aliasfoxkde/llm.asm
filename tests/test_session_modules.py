"""Tests for session modules."""

import pytest
from pathlib import Path
import sys

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from session.coordinator import SessionCoordinator
from session.state import SessionState, EventKind
from session.ledger import EventLedger
from session.checkpoint import CheckpointManager


class TestSessionCoordinator:
    """Test SessionCoordinator."""

    def test_coordinator_initialization(self):
        """Test that coordinator can be initialized."""
        coordinator = SessionCoordinator()
        assert coordinator is not None

    def test_coordinator_has_required_methods(self):
        """Test that coordinator has required methods."""
        coordinator = SessionCoordinator()
        assert hasattr(coordinator, 'create_session')
        assert hasattr(coordinator, 'get_session')


class TestSessionState:
    """Test SessionState."""

    def test_session_state_exists(self):
        """Test that SessionState enum exists."""
        assert SessionState is not None
        assert hasattr(SessionState, 'CREATED')

    def test_event_kind_exists(self):
        """Test that EventKind enum exists."""
        assert EventKind is not None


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
        manager = CheckpointManager()
        assert manager is not None

    def test_checkpoint_manager_has_required_methods(self):
        """Test that checkpoint manager has required methods."""
        manager = CheckpointManager()
        assert hasattr(manager, 'save')
        assert hasattr(manager, 'load')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
