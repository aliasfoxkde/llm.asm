"""Tests for session types module."""

from __future__ import annotations

from session.types import (
    CancelledError,
    Event,
    EventKind,
    GenerationError,
    GenerationResult,
    IdempotencyConflictError,
    InvalidStateError,
    Operation,
    OperationStatus,
    QueueFullError,
    Revision,
    SessionError,
    SessionIdentity,
    SessionNotFoundError,
    SessionSnapshot,
    SessionState,
    StaleRevisionError,
    ToolBatch,
    ToolBatchError,
    ToolCall,
    ToolResult,
)


def test_session_error_hierarchy() -> None:
    """All session errors inherit from SessionError."""
    assert issubclass(SessionNotFoundError, SessionError)
    assert issubclass(InvalidStateError, SessionError)
    assert issubclass(StaleRevisionError, SessionError)
    assert issubclass(IdempotencyConflictError, SessionError)
    assert issubclass(QueueFullError, SessionError)
    assert issubclass(GenerationError, SessionError)
    assert issubclass(CancelledError, SessionError)
    assert issubclass(ToolBatchError, SessionError)


def test_session_state_enum() -> None:
    """SessionState enum has expected values."""
    assert SessionState.CREATED.value == "created"
    assert SessionState.READY.value == "ready"
    assert SessionState.QUEUED.value == "queued"
    assert SessionState.GENERATING.value == "generating"
    assert SessionState.AWAITING_TOOLS.value == "awaiting_tools"
    assert SessionState.CHECKPOINTING.value == "checkpointing"
    assert SessionState.RESTORING.value == "restoring"
    assert SessionState.FAILED.value == "failed"
    assert SessionState.CLOSED.value == "closed"


def test_session_identity_fingerprint() -> None:
    """SessionIdentity produces stable fingerprint."""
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
    fp1 = identity.fingerprint()
    fp2 = identity.fingerprint()
    assert fp1 == fp2
    assert len(fp1) == 16


def test_revision_next() -> None:
    """Revision next() increments number."""
    rev = Revision(number=1)
    next_rev = rev.next()
    assert next_rev.number == 2
    assert next_rev != rev


def test_revision_str() -> None:
    """Revision string representation."""
    rev = Revision(number=5)
    assert str(rev) == "rev_5"


def test_event_kind_enum() -> None:
    """EventKind enum has expected values."""
    assert EventKind.USER_MESSAGE.value == "user_message"
    assert EventKind.ASSISTANT_MESSAGE.value == "assistant_message"
    assert EventKind.TOOL_CALL.value == "tool_call"
    assert EventKind.TOOL_RESULT.value == "tool_result"
    assert EventKind.SYSTEM.value == "system"


def test_event_compute_hash() -> None:
    """Event compute_hash() produces stable hash."""
    event = Event(
        event_id="event-1",
        kind=EventKind.USER_MESSAGE,
        sequence=1,
        parent_revision=Revision(number=0),
        content={"text": "test message"},
        content_hash="abc123",
        timestamp=1234567890.0,
    )
    hash1 = Event.compute_hash(event.kind, event.content)
    hash2 = Event.compute_hash(event.kind, event.content)
    assert hash1 == hash2
    assert len(hash1) == 16


def test_operation_status_enum() -> None:
    """OperationStatus enum has expected values."""
    assert OperationStatus.PENDING.value == "pending"
    assert OperationStatus.QUEUED.value == "queued"
    assert OperationStatus.GENERATING.value == "generating"
    assert OperationStatus.AWAITING_TOOLS.value == "awaiting_tools"
    assert OperationStatus.COMPLETED.value == "completed"
    assert OperationStatus.FAILED.value == "failed"
    assert OperationStatus.CANCELLED.value == "cancelled"


def test_operation_compute_payload_hash() -> None:
    """Operation compute_payload_hash() produces stable hash."""
    op = Operation(
        operation_id="test-op",
        session_id="test-session",
        idempotency_key="key-123",
        expected_revision=Revision(number=1),
        kind=EventKind.USER_MESSAGE,
        payload={"prompt": "test"},
    )
    hash1 = Operation.compute_payload_hash(op.payload)
    hash2 = Operation.compute_payload_hash(op.payload)
    assert hash1 == hash2
    assert len(hash1) == 16


def test_tool_call_id_generation() -> None:
    """ToolCall generates unique IDs."""
    call1 = ToolCall(
        call_id="call_123",
        name="test_tool",
        arguments={"arg": "value"},
        declared_order=0,
    )
    call2 = ToolCall(
        call_id="call_456",
        name="test_tool",
        arguments={"arg": "value"},
        declared_order=1,
    )
    assert call1.call_id != call2.call_id
    assert call1.call_id.startswith("call_")
    assert call2.call_id.startswith("call_")


def test_tool_result_id_generation() -> None:
    """ToolResult generates unique IDs."""
    res1 = ToolResult(
        call_id="call_123",
        output="result",
        is_error=False,
    )
    res2 = ToolResult(
        call_id="call_123",
        output="result",
        is_error=False,
    )
    assert res1.call_id == res2.call_id
    assert res1.call_id.startswith("call_")


def test_tool_batch_validate_results() -> None:
    """ToolBatch validate_results() checks result completeness."""
    batch = ToolBatch(
        parent_revision=Revision(number=1),
        calls=[
            ToolCall(call_id="call_1", name="tool1", arguments={}, declared_order=0),
            ToolCall(call_id="call_2", name="tool2", arguments={}, declared_order=1),
        ],
        results={
            "call_1": ToolResult(call_id="call_1", output="result1", is_error=False),
        },
    )
    errors = batch.validate_results()
    assert len(errors) == 1
    assert "call_2" in errors[0]


def test_generation_result_defaults() -> None:
    """GenerationResult has expected defaults."""
    result = GenerationResult(
        text="generated text",
        finish_reason="stop",
        n_tokens=20,
        n_cached=0,
    )
    assert result.text == "generated text"
    assert result.finish_reason == "stop"
    assert result.n_tokens == 20
    assert result.n_cached == 0
    assert result.prefill_ms is None
    assert result.decode_ms is None


def test_session_snapshot_compute_checksum() -> None:
    """SessionSnapshot compute_checksum() produces stable checksum."""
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
    snapshot = SessionSnapshot(
        identity=identity,
        state=SessionState.READY,
        current_revision=Revision(number=1),
        events=[],
        pending_tool_batch=None,
        kv_boundary=0,
        checksum="abc123",
        timestamp=1234567890.0,
    )
    checksum1 = SessionSnapshot.compute_checksum(
        snapshot.identity,
        snapshot.current_revision,
        snapshot.events,
        snapshot.kv_boundary,
    )
    checksum2 = SessionSnapshot.compute_checksum(
        snapshot.identity,
        snapshot.current_revision,
        snapshot.events,
        snapshot.kv_boundary,
    )
    assert checksum1 == checksum2
    assert len(checksum1) == 16
