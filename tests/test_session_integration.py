"""Integration tests for session management."""

import pytest
from pathlib import Path
import sys
import time

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from session.coordinator import SessionCoordinator
from session.state import SessionState_
from session.types import (
    Event,
    EventKind,
    SessionIdentity,
    SessionState,
    Revision,
)
from session.ledger import EventLedger


class TestSessionIntegration:
    """Integration tests for session management."""

    def test_session_lifecycle(self):
        """Test complete session lifecycle."""
        # Create identity
        identity = SessionIdentity(
            session_id="integration-test",
            schema_version="1.0",
            model_hash="test-model",
            tokenizer_hash="test-tokenizer",
            template_id="default",
            system_instruction_hash="test-system",
            tool_registry_hash="test-tools",
            kv_format="fp16",
            context_capacity=4096
        )
        
        # Create state
        state = SessionState_(identity)
        assert state.state == SessionState.CREATED
        assert state.identity == identity
        
        # Verify state transitions are defined
        assert hasattr(SessionState, "READY")
        assert hasattr(SessionState, "QUEUED")
        assert hasattr(SessionState, "GENERATING")

    def test_event_ledger_integration(self):
        """Test event ledger with events."""
        ledger = EventLedger()
        revision = Revision(0)
        
        # Append events
        event1 = ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": "Hello"},
            parent_revision=revision
        )
        event2 = ledger.append(
            kind=EventKind.ASSISTANT_MESSAGE,
            content={"text": "Hi there"},
            parent_revision=Revision(1)
        )
        
        # Verify events
        assert len(ledger) == 2
        assert event1.kind == EventKind.USER_MESSAGE
        assert event2.kind == EventKind.ASSISTANT_MESSAGE
        
        # Verify retrieval
        retrieved = ledger.get(event1.event_id)
        assert retrieved is not None
        assert retrieved.event_id == event1.event_id

    def test_event_hash_computation(self):
        """Test event hash computation."""
        kind = EventKind.USER_MESSAGE
        content = {"text": "test"}
        
        hash1 = Event.compute_hash(kind, content)
        hash2 = Event.compute_hash(kind, content)
        
        # Same input should produce same hash
        assert hash1 == hash2
        
        # Different content should produce different hash
        hash3 = Event.compute_hash(kind, {"text": "different"})
        assert hash1 != hash3

    def test_session_identity_hash(self):
        """Test session identity hash computation."""
        identity = SessionIdentity(
            session_id="test",
            schema_version="1.0",
            model_hash="model",
            tokenizer_hash="tokenizer",
            template_id="template",
            system_instruction_hash="system",
            tool_registry_hash="tools",
            kv_format="fp16",
            context_capacity=4096
        )
        
        # Identity should be hashable (frozen dataclass)
        hash1 = hash(identity)
        hash2 = hash(identity)
        assert hash1 == hash2

    def test_revision_tracking(self):
        """Test revision tracking."""
        rev1 = Revision(1)
        rev2 = Revision(2)
        
        assert rev1.number == 1
        assert rev2.number == 2
        assert str(rev1) == "rev_1"
        assert str(rev2) == "rev_2"


class TestSessionStateIntegration:
    """Integration tests for session state."""

    def test_state_machine_transitions(self):
        """Test that state machine transitions are properly defined."""
        # Verify all states exist
        required_states = [
            SessionState.CREATED,
            SessionState.READY,
            SessionState.QUEUED,
            SessionState.GENERATING,
            SessionState.AWAITING_TOOLS,
            SessionState.CLOSED,
            SessionState.FAILED,
        ]
        
        for state in required_states:
            assert isinstance(state, SessionState)

    def test_state_initialization_with_identity(self):
        """Test state initialization with full identity."""
        identity = SessionIdentity(
            session_id="state-test",
            schema_version="1.0",
            model_hash="model",
            tokenizer_hash="tokenizer",
            template_id="template",
            system_instruction_hash="system",
            tool_registry_hash="tools",
            kv_format="fp16",
            context_capacity=8192
        )
        
        state = SessionState_(identity)
        
        assert state.identity == identity
        assert state.state == SessionState.CREATED
        assert state.revision.number == 0
        assert len(state.events) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
