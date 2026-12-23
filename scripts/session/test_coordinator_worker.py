"""Tests for SessionCoordinator worker loop, operations and tool-batch flows."""

from __future__ import annotations

import threading

import pytest

from session.adapter import FakeEngineAdapter
from session.coordinator import SessionCoordinator
from session.types import (
    GenerationError,
    GenerationResult,
    InvalidStateError,
    OperationStatus,
    QueueFullError,
    Revision,
    SessionIdentity,
    SessionState,
    StaleRevisionError,
    ToolCall,
    ToolResult,
)


def make_coordinator(adapter: FakeEngineAdapter | None = None, **kwargs) -> SessionCoordinator:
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
    return SessionCoordinator(identity=identity, adapter=adapter or FakeEngineAdapter(), **kwargs)


def test_worker_processes_user_message_end_to_end() -> None:
    """start() + submit_user_message() processes to COMPLETED with result."""
    adapter = FakeEngineAdapter()
    coordinator = make_coordinator(adapter)
    coordinator.start()
    try:
        op = coordinator.submit_user_message("hello", Revision(0), "key-1")
        done = coordinator.wait_for_operation(op.operation_id, timeout=5.0)
        assert done is not None
        assert done.status == OperationStatus.COMPLETED
        assert done.result is not None
        assert done.result["text"] == "Generated response 1"
        assert done.result["finish_reason"] == "stop"
        assert coordinator.state == SessionState.READY
        assert coordinator.revision.number == 2  # user event + assistant event
    finally:
        coordinator.stop()


def test_idempotent_resubmit_returns_same_operation() -> None:
    """Resubmitting with the same idempotency key returns the original operation."""
    adapter = FakeEngineAdapter()
    coordinator = make_coordinator(adapter)
    coordinator.start()
    try:
        op1 = coordinator.submit_user_message("hello", Revision(0), "key-dup")
        done = coordinator.wait_for_operation(op1.operation_id, timeout=5.0)
        assert done is not None
        assert done.status == OperationStatus.COMPLETED
        op2 = coordinator.submit_user_message("hello", Revision(2), "key-dup")
        assert op2.operation_id == op1.operation_id
        assert op2.status == OperationStatus.COMPLETED
    finally:
        coordinator.stop()


def test_stale_revision_rejected() -> None:
    """submit_user_message with wrong expected revision raises StaleRevisionError."""
    coordinator = make_coordinator()
    coordinator.start()
    try:
        with pytest.raises(StaleRevisionError):
            coordinator.submit_user_message("hello", Revision(5), "key-1")
    finally:
        coordinator.stop()


def test_queue_full_rejected() -> None:
    """Queue at capacity raises QueueFullError."""
    adapter = FakeEngineAdapter()
    adapter.set_generation_delay(0.5)
    coordinator = make_coordinator(adapter, queue_capacity=1)
    coordinator.start()
    try:
        coordinator.submit_user_message("one", Revision(0), "key-1")
        with pytest.raises(QueueFullError):
            coordinator.submit_user_message("two", Revision(0), "key-2")
    finally:
        coordinator.stop()


def test_cancel_queued_operation() -> None:
    """cancel_operation removes a queued operation and marks it CANCELLED."""
    adapter = FakeEngineAdapter()
    adapter.set_generation_delay(1.0)
    coordinator = make_coordinator(adapter)
    coordinator.start()
    try:
        op1 = coordinator.submit_user_message("one", Revision(0), "key-1")
        op2 = coordinator.submit_user_message("two", Revision(0), "key-2")
        # Wait until the worker picks up op1 so op2 is still queued
        for _ in range(100):
            if coordinator.get_status()["active_operation"] == op1.operation_id:
                break
            threading.Event().wait(0.05)
        assert coordinator.cancel_operation(op2.operation_id) is True
        assert coordinator.queue_length == 0
        done = coordinator.wait_for_operation(op1.operation_id, timeout=5.0)
        assert done is not None
        assert done.status == OperationStatus.COMPLETED
        # op2 was cancelled; worker never processed it
        assert coordinator.revision.number == 2
    finally:
        coordinator.stop()


def test_cancel_unknown_operation_returns_false() -> None:
    """cancel_operation with unknown id returns False."""
    coordinator = make_coordinator()
    assert coordinator.cancel_operation("nope") is False


def test_wait_for_unknown_operation_returns_none() -> None:
    """wait_for_operation with unknown id returns None."""
    coordinator = make_coordinator()
    assert coordinator.wait_for_operation("nope", timeout=0.2) is None


def test_submit_tool_results_without_batch_raises() -> None:
    """submit_tool_results with no active batch raises InvalidStateError."""
    coordinator = make_coordinator()
    coordinator.start()
    try:
        with pytest.raises(InvalidStateError, match="No pending tool batch"):
            coordinator.submit_tool_results(
                [ToolResult(call_id="c1", output="ok", is_error=False, error_message=None)],
                Revision(0),
                "key-1",
            )
    finally:
        coordinator.stop()


def test_tool_call_flow_end_to_end() -> None:
    """Generation with tool_calls -> AWAITING_TOOLS -> add results -> commit -> continuation."""
    adapter = FakeEngineAdapter()
    calls = [ToolCall(call_id="c1", name="get_weather", arguments={"city": "SF"}, declared_order=0)]
    adapter.set_next_result(
        GenerationResult(
            text="",
            finish_reason="tool_calls",
            n_tokens=5,
            n_cached=0,
            tool_calls=calls,
        )
    )
    coordinator = make_coordinator(adapter)
    coordinator.start()
    try:
        op = coordinator.submit_user_message("weather?", Revision(0), "key-1")
        done = coordinator.wait_for_operation(op.operation_id, timeout=5.0)
        assert done is not None
        assert done.status == OperationStatus.COMPLETED
        assert coordinator.has_pending_tool_batch
        assert coordinator.get_pending_tool_calls() == ["c1"]

        # Add the tool result; batch completes
        complete = coordinator.add_tool_result(
            ToolResult(call_id="c1", output="sunny", is_error=False, error_message=None)
        )
        assert complete is True

        # Commit the batch -> continuation generation
        rev = coordinator.revision
        commit_op = coordinator.commit_tool_batch(rev, "key-commit")
        done2 = coordinator.wait_for_operation(commit_op.operation_id, timeout=5.0)
        assert done2 is not None
        assert done2.status == OperationStatus.COMPLETED
        assert not coordinator.has_pending_tool_batch
        assert adapter.generation_count == 2
    finally:
        coordinator.stop()


def test_commit_incomplete_batch_raises() -> None:
    """commit_tool_batch with incomplete batch raises InvalidStateError."""
    adapter = FakeEngineAdapter()
    calls = [
        ToolCall(call_id="c1", name="a", arguments={}, declared_order=0),
        ToolCall(call_id="c2", name="b", arguments={}, declared_order=1),
    ]
    adapter.set_next_result(
        GenerationResult(
            text="", finish_reason="tool_calls", n_tokens=5, n_cached=0, tool_calls=calls
        )
    )
    coordinator = make_coordinator(adapter)
    coordinator.start()
    try:
        op = coordinator.submit_user_message("go", Revision(0), "key-1")
        coordinator.wait_for_operation(op.operation_id, timeout=5.0)
        coordinator.add_tool_result(
            ToolResult(call_id="c1", output="ok", is_error=False, error_message=None)
        )
        with pytest.raises(InvalidStateError, match="Batch incomplete"):
            coordinator.commit_tool_batch(coordinator.revision, "key-commit")
    finally:
        coordinator.stop()


def test_generation_failure_marks_failed() -> None:
    """Adapter generation error marks the operation FAILED and session FAILED."""
    adapter = FakeEngineAdapter()
    adapter.set_next_error(GenerationError("boom"))
    coordinator = make_coordinator(adapter)
    coordinator.start()
    try:
        op = coordinator.submit_user_message("hello", Revision(0), "key-1")
        done = coordinator.wait_for_operation(op.operation_id, timeout=5.0)
        assert done is not None
        assert done.status == OperationStatus.FAILED
        assert "boom" in (done.error or "")
        assert coordinator.state == SessionState.FAILED
    finally:
        coordinator.stop()


def test_get_operation_after_completion() -> None:
    """get_operation finds completed operations via transaction records."""
    adapter = FakeEngineAdapter()
    coordinator = make_coordinator(adapter)
    coordinator.start()
    try:
        op = coordinator.submit_user_message("hello", Revision(0), "key-1")
        coordinator.wait_for_operation(op.operation_id, timeout=5.0)
        found = coordinator.get_operation(op.operation_id)
        assert found is not None
        assert found.status == OperationStatus.COMPLETED
        assert found.result is not None
    finally:
        coordinator.stop()


def test_stop_closes_session() -> None:
    """stop() marks the session CLOSED."""
    coordinator = make_coordinator()
    coordinator.start()
    coordinator.stop()
    assert coordinator.state == SessionState.CLOSED


def test_start_idempotent() -> None:
    """Double start() does not spawn a second worker."""
    coordinator = make_coordinator()
    coordinator.start()
    try:
        coordinator.start()  # no-op
        op = coordinator.submit_user_message("hello", Revision(0), "key-1")
        done = coordinator.wait_for_operation(op.operation_id, timeout=5.0)
        assert done is not None
        assert done.status == OperationStatus.COMPLETED
    finally:
        coordinator.stop()


def test_cancel_in_flight_operation() -> None:
    """cancel_operation on the active operation sets its cancel event."""
    adapter = FakeEngineAdapter()
    adapter.set_generation_delay(2.0)
    coordinator = make_coordinator(adapter)
    coordinator.start()
    try:
        op = coordinator.submit_user_message("hello", Revision(0), "key-1")
        # Wait until the worker picks it up
        deadline = threading.Event()
        for _ in range(50):
            if coordinator.get_status()["active_operation"] == op.operation_id:
                break
            deadline.wait(0.05)
        assert coordinator.cancel_operation(op.operation_id) is True
        done = coordinator.wait_for_operation(op.operation_id, timeout=5.0)
        assert done is not None
        assert done.status == OperationStatus.CANCELLED
        assert coordinator.state == SessionState.READY
    finally:
        coordinator.stop()
