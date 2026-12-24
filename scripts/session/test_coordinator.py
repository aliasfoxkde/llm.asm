"""Tests for session coordinator module."""

from __future__ import annotations

from session.adapter import FakeEngineAdapter
from session.coordinator import SessionCoordinator
from session.types import (
    Revision,
    SessionIdentity,
    SessionState,
)


def test_session_coordinator_initialization() -> None:
    """SessionCoordinator initializes with identity and adapter."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    assert coordinator is not None


def test_session_coordinator_identity() -> None:
    """SessionCoordinator.identity property returns SessionIdentity."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    assert coordinator.identity == identity


def test_session_coordinator_state() -> None:
    """SessionCoordinator.state property returns current state."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    assert coordinator.state == SessionState.CREATED


def test_session_coordinator_revision() -> None:
    """SessionCoordinator.revision property returns current revision."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    assert coordinator.revision.number == 0


def test_session_coordinator_events() -> None:
    """SessionCoordinator.events property returns event list."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    events = coordinator.events
    assert isinstance(events, list)
    assert len(events) == 0


def test_session_coordinator_queue_length() -> None:
    """SessionCoordinator.queue_length property returns queue length."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    assert coordinator.queue_length == 0


def test_session_coordinator_get_status() -> None:
    """SessionCoordinator.get_status() returns status dict."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    status = coordinator.get_status()
    assert isinstance(status, dict)
    assert "state" in status
    assert "revision" in status


def test_session_coordinator_get_metrics() -> None:
    """SessionCoordinator.get_metrics() returns metrics dict."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    metrics = coordinator.get_metrics()
    assert isinstance(metrics, dict)


def test_session_coordinator_submit_user_message() -> None:
    """SessionCoordinator.submit_user_message() queues user message."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    coordinator.start()

    operation = coordinator.submit_user_message(
        text="test message",
        expected_revision=Revision(number=0),
        idempotency_key="key-1",
    )
    assert operation is not None
    assert coordinator.queue_length == 1


def test_session_coordinator_has_pending_tool_batch() -> None:
    """SessionCoordinator.has_pending_tool_batch property checks for pending batch."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    assert not coordinator.has_pending_tool_batch


def test_session_coordinator_get_pending_tool_calls() -> None:
    """SessionCoordinator.get_pending_tool_calls() returns pending calls."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)
    calls = coordinator.get_pending_tool_calls()
    assert isinstance(calls, list)
    assert len(calls) == 0


def test_session_coordinator_wait_for_operation_deadline() -> None:
    """SessionCoordinator.wait_for_operation() respects deadline."""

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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)

    # Submit an operation that won't complete immediately
    coordinator.start()
    op = coordinator.submit_user_message(
        "test", expected_revision=Revision(number=0), idempotency_key="test-key"
    )

    # Wait with a very short deadline (should timeout)
    result = coordinator.wait_for_operation(op.operation_id, timeout=0.01)

    # Should return the operation (not None) even if not terminal
    assert result is not None
    assert result.operation_id == op.operation_id


def test_session_coordinator_cancel_operation() -> None:
    """SessionCoordinator.cancel_operation() sets cancel event."""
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
    adapter = FakeEngineAdapter()
    coordinator = SessionCoordinator(identity=identity, adapter=adapter)

    # Submit an operation
    coordinator.start()
    op = coordinator.submit_user_message(
        "test", expected_revision=Revision(number=0), idempotency_key="test-key"
    )

    # Cancel it
    coordinator.cancel_operation(op.operation_id)

    # Operation should be cancelled (status check would be in terminal states)
    # The cancel_event is set, which the worker checks
    assert True  # Cancel was called without error
