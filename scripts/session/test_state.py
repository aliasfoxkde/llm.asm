"""Tests for session state module."""

from __future__ import annotations

from session.state import SessionState_
from session.types import (
    EventKind,
    InvalidStateError,
    Revision,
    SessionIdentity,
    SessionState,
)


def test_session_state_initialization() -> None:
    """SessionState_ initializes with CREATED state."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    assert state.state == SessionState.CREATED
    assert state.revision == Revision(number=0)


def test_session_state_identity_property() -> None:
    """SessionState_.identity property returns SessionIdentity."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    assert state.identity == identity


def test_session_state_revision_property() -> None:
    """SessionState_.revision property returns current revision."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    assert state.revision == Revision(number=0)


def test_session_state_transition_to_ready() -> None:
    """SessionState_.transition_to() transitions to READY."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    state.transition_to(SessionState.READY)
    assert state.state == SessionState.READY


def test_session_state_mark_ready() -> None:
    """SessionState_.mark_ready() transitions to READY."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    state.mark_ready()
    assert state.state == SessionState.READY


def test_session_state_mark_generating() -> None:
    """SessionState_.mark_generating() transitions to GENERATING."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    state.mark_ready()
    state.mark_queued()
    state.mark_generating()
    assert state.state == SessionState.GENERATING


def test_session_state_mark_awaiting_tools() -> None:
    """SessionState_.mark_awaiting_tools() transitions to AWAITING_TOOLS."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    state.mark_ready()
    state.mark_queued()
    state.mark_generating()
    state.mark_awaiting_tools()
    assert state.state == SessionState.AWAITING_TOOLS


def test_session_state_mark_closed() -> None:
    """SessionState_.mark_closed() transitions to CLOSED."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    state.transition_to(SessionState.READY)
    state.mark_closed()
    assert state.state == SessionState.CLOSED


def test_session_state_mark_failed() -> None:
    """SessionState_.mark_failed() transitions to FAILED."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    state.transition_to(SessionState.READY)
    state.mark_failed()
    assert state.state == SessionState.FAILED


def test_session_state_append_event() -> None:
    """SessionState_.append_event() adds events."""
    from session.types import Event

    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    event = Event(
        event_id="evt-1",
        kind=EventKind.USER_MESSAGE,
        sequence=0,
        parent_revision=Revision(number=0),
        content={"text": "test message"},
        content_hash="abc123",
        timestamp=1234567890.0,
    )
    state.append_event(event)
    assert len(state.events) == 1


def test_session_state_events_property() -> None:
    """SessionState_.events property returns event list."""
    from session.types import Event

    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    event = Event(
        event_id="evt-1",
        kind=EventKind.USER_MESSAGE,
        sequence=0,
        parent_revision=Revision(number=0),
        content={"text": "test message"},
        content_hash="abc123",
        timestamp=1234567890.0,
    )
    state.append_event(event)
    events = state.events
    assert len(events) == 1


def test_session_state_snapshot() -> None:
    """SessionState_.snapshot() creates SessionSnapshot."""
    from session.types import Event

    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    event = Event(
        event_id="evt-1",
        kind=EventKind.USER_MESSAGE,
        sequence=0,
        parent_revision=Revision(number=0),
        content={"text": "test message"},
        content_hash="abc123",
        timestamp=1234567890.0,
    )
    state.append_event(event)
    snapshot = state.snapshot()
    assert snapshot is not None
    assert snapshot.identity.session_id == "test-session"


def test_session_state_restore_from_snapshot() -> None:
    """SessionState_.restore_from_snapshot() restores state."""
    from session.types import Event

    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    event = Event(
        event_id="evt-1",
        kind=EventKind.USER_MESSAGE,
        sequence=0,
        parent_revision=Revision(number=0),
        content={"text": "test message"},
        content_hash="abc123",
        timestamp=1234567890.0,
    )
    state.append_event(event)
    snapshot = state.snapshot()

    new_state = SessionState_(identity)
    new_state.restore_from_snapshot(snapshot)
    assert len(new_state.events) == 1


def test_session_state_invalid_transition() -> None:
    """SessionState_.transition_to() raises InvalidStateError for invalid transitions."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    state = SessionState_(identity)
    state.mark_ready()

    try:
        state.transition_to(SessionState.GENERATING)
        raise AssertionError("Should have raised InvalidStateError")
    except InvalidStateError:
        pass
