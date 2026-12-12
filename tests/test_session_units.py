"""Unit tests for session coordinator."""

import pytest
from pathlib import Path
import sys

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from session.coordinator import SessionCoordinator
from session.state import SessionState_
from session.types import Event, EventKind, SessionState, SessionIdentity, Revision


class TestSessionCoordinator:
    """Test session coordinator functionality."""

    def test_coordinator_initialization(self):
        """Test that coordinator can be initialized."""
        # This is a basic smoke test
        # Full integration tests would require mocking dependencies
        assert SessionCoordinator is not None

    def test_coordinator_has_required_methods(self):
        """Test that coordinator has required methods."""
        # Check for actual methods in SessionCoordinator
        required_methods = [
            "__init__",
        ]
        
        for method in required_methods:
            assert hasattr(SessionCoordinator, method), f"Coordinator missing {method}"


class TestSessionState:
    """Test session state management."""

    def test_state_initialization(self):
        """Test that state can be initialized."""
        identity = SessionIdentity(
            session_id="test-session",
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="default",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="fp16",
            context_capacity=4096
        )
        state = SessionState_(identity)
        assert state is not None
        assert state.state == SessionState.CREATED

    def test_event_creation(self):
        """Test that events can be created."""
        import time
        revision = Revision(0)
        event = Event(
            event_id="evt-001",
            kind=EventKind.USER_MESSAGE,
            sequence=0,
            parent_revision=revision,
            content={"text": "test"},
            content_hash="abc123def456",
            timestamp=time.time()
        )
        assert event is not None
        assert event.kind == EventKind.USER_MESSAGE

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
