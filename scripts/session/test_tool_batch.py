"""Tests for session tool_batch module."""

from __future__ import annotations

from session.tool_batch import (
    PendingToolCall,
    ToolBatchManager,
    ToolBatchTransaction,
)
from session.types import ToolCall, ToolResult


def test_pending_tool_call_from_tool_call() -> None:
    """PendingToolCall.from_tool_call() creates pending call."""
    tc = ToolCall(
        call_id="call_123",
        name="test_tool",
        arguments={"arg": "value"},
        declared_order=0,
    )
    pending = PendingToolCall.from_tool_call(tc, order=0)
    assert pending.call_id == "call_123"
    assert pending.name == "test_tool"
    assert pending.arguments == {"arg": "value"}
    assert pending.declared_order == 0


def test_tool_batch_transaction_new_id() -> None:
    """ToolBatchTransaction.new_id() generates unique IDs."""
    id1 = ToolBatchTransaction.new_id()
    id2 = ToolBatchTransaction.new_id()
    assert id1 != id2
    assert id1.startswith("batch_")


def test_tool_batch_transaction_is_complete() -> None:
    """ToolBatchTransaction.is_complete() checks completion."""
    batch = ToolBatchTransaction(
        batch_id="batch_1",
        assistant_message_id="msg_1",
        pending_calls=[
            PendingToolCall(
                call_id="call_1",
                name="tool1",
                arguments={},
                declared_order=0,
            ),
        ],
    )
    assert not batch.is_complete

    batch.collected_results["call_1"] = ToolResult(
        call_id="call_1",
        output="result",
        is_error=False,
    )
    assert batch.is_complete


def test_tool_batch_transaction_missing_calls() -> None:
    """ToolBatchTransaction.missing_calls() returns missing call IDs."""
    batch = ToolBatchTransaction(
        batch_id="batch_1",
        assistant_message_id="msg_1",
        pending_calls=[
            PendingToolCall(
                call_id="call_1",
                name="tool1",
                arguments={},
                declared_order=0,
            ),
            PendingToolCall(
                call_id="call_2",
                name="tool2",
                arguments={},
                declared_order=1,
            ),
        ],
    )
    batch.collected_results["call_1"] = ToolResult(
        call_id="call_1",
        output="result1",
        is_error=False,
    )
    missing = batch.missing_calls
    assert len(missing) == 1
    assert "call_2" in missing


def test_tool_batch_transaction_add_result() -> None:
    """ToolBatchTransaction.add_result() adds result."""
    batch = ToolBatchTransaction(
        batch_id="batch_1",
        assistant_message_id="msg_1",
        pending_calls=[
            PendingToolCall(
                call_id="call_1",
                name="tool1",
                arguments={},
                declared_order=0,
            ),
        ],
    )
    result = ToolResult(
        call_id="call_1",
        output="result",
        is_error=False,
    )
    batch.add_result(result)
    assert "call_1" in batch.collected_results
    assert batch.collected_results["call_1"] == result


def test_tool_batch_transaction_get_ordered_results() -> None:
    """ToolBatchTransaction.get_ordered_results() returns ordered results."""
    batch = ToolBatchTransaction(
        batch_id="batch_1",
        assistant_message_id="msg_1",
        pending_calls=[
            PendingToolCall(
                call_id="call_1",
                name="tool1",
                arguments={},
                declared_order=0,
            ),
            PendingToolCall(
                call_id="call_2",
                name="tool2",
                arguments={},
                declared_order=1,
            ),
        ],
    )
    batch.collected_results["call_2"] = ToolResult(
        call_id="call_2",
        output="result2",
        is_error=False,
    )
    batch.collected_results["call_1"] = ToolResult(
        call_id="call_1",
        output="result1",
        is_error=False,
    )
    ordered = batch.get_ordered_results()
    assert len(ordered) == 2
    assert ordered[0].call_id == "call_1"
    assert ordered[1].call_id == "call_2"


def test_tool_batch_manager_initialization() -> None:
    """ToolBatchManager initializes with no active batch."""
    manager = ToolBatchManager()
    assert manager.active_batch is None
    assert not manager.has_active_batch


def test_tool_batch_manager_begin_batch() -> None:
    """ToolBatchManager.begin_batch() creates batch."""
    manager = ToolBatchManager()
    batch = manager.begin_batch(
        assistant_message_id="msg_1",
        tool_calls=[
            ToolCall(
                call_id="call_1",
                name="tool1",
                arguments={},
                declared_order=0,
            ),
        ],
    )
    assert batch.assistant_message_id == "msg_1"
    assert len(batch.pending_calls) == 1
    assert manager.has_active_batch


def test_tool_batch_manager_commit_batch() -> None:
    """ToolBatchManager.commit_batch() commits and returns results."""
    manager = ToolBatchManager()
    manager.begin_batch(
        assistant_message_id="msg_1",
        tool_calls=[
            ToolCall(
                call_id="call_1",
                name="tool1",
                arguments={},
                declared_order=0,
            ),
        ],
    )
    manager.add_result(
        ToolResult(
            call_id="call_1",
            output="result",
            is_error=False,
        )
    )
    results = manager.commit_batch()
    assert len(results) == 1
    assert results[0].call_id == "call_1"
    assert not manager.has_active_batch
