"""Unit tests for session coordinator."""

import pytest
from pathlib import Path
import sys

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from session.coordinator import SessionCoordinator
from session.state import SessionState_
from session.types import Event, EventKind, SessionState, SessionIdentity


class TestSessionCoordinator:
    """Test session coordinator functionality."""

    def test_coordinator_initialization(self):
        """Test that coordinator can be initialized."""
        # This is a basic smoke test
        # Full integration tests would require mocking dependencies
        assert SessionCoordinator is not None

    def test_coordinator_has_required_methods(self):
        """Test that coordinator has required methods."""
        required_methods = [
            "start_session",
            "end_session",
            "process_event",
        ]
        
        for method in required_methods:
            assert hasattr(SessionCoordinator, method), f"Coordinator missing {method}"


class TestSessionState:
    """Test session state management."""

    def test_state_initialization(self):
        """Test that state can be initialized."""
        identity = SessionIdentity(session_id="test-session", user_id="test-user")
        state = SessionState_(identity)
        assert state is not None
        assert state.state == SessionState.CREATED

    def test_event_creation(self):
        """Test that events can be created."""
        event = Event(
            event_kind=EventKind.USER_MESSAGE,
            data={"content": "test"}
        )
        assert event is not None
        assert event.event_kind == EventKind.USER_MESSAGE

    def test_event_kinds_exist(self):
        """Test that required event kinds exist."""
        required_kinds = [
            "USER_MESSAGE",
            "ASSISTANT_MESSAGE",
            "TOOL_CALL",
            "TOOL_RESULT",
        ]
        
        for kind in required_kinds:
            assert hasattr(EventKind, kind), f"EventKind missing {kind}"

    def test_session_states_exist(self):
        """Test that required session states exist."""
        required_states = [
            "CREATED",
            "READY",
            "QUEUED",
            "GENERATING",
            "AWAITING_TOOLS",
            "CLOSED",
            "FAILED",
        ]
        
        for state in required_states:
            assert hasattr(SessionState, state), f"SessionState missing {state}"


class TestSessionLedger:
    """Test session ledger functionality."""

    def test_ledger_import(self):
        """Test that ledger can be imported."""
        from session.ledger import EventLedger
        assert EventLedger is not None

    def test_ledger_has_required_methods(self):
        """Test that ledger has required methods."""
        from session.ledger import EventLedger
        
        required_methods = [
            "append",
            "get_events",
        ]
        
        for method in required_methods:
            assert hasattr(EventLedger, method), f"EventLedger missing {method}"


class TestSessionCheckpoint:
    """Test session checkpoint functionality."""

    def test_checkpoint_import(self):
        """Test that checkpoint can be imported."""
        from session.checkpoint import CheckpointManager
        assert CheckpointManager is not None

    def test_checkpoint_has_required_methods(self):
        """Test that checkpoint has required methods."""
        from session.checkpoint import CheckpointManager
        
        required_methods = [
            "save",
            "load",
        ]
        
        for method in required_methods:
            assert hasattr(CheckpointManager, method), f"CheckpointManager missing {method}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
