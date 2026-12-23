"""Tests to close remaining coverage gaps in session modules."""

from __future__ import annotations

import json
import os
import tempfile
import time

import pytest

from session.adapter import FakeEngineAdapter
from session.checkpoint import CheckpointManager, SessionManifest
from session.engine_adapter import ServerEngineAdapter
from session.ledger import EventLedger
from session.state import SessionState_
from session.tool_batch import PendingToolCall, ToolBatchManager, ToolBatchTransaction
from session.transactions import Transaction, TransactionManager
from session.types import (
    EventKind,
    GenerationError,
    IdempotencyConflictError,
    InvalidStateError,
    Operation,
    Revision,
    SessionIdentity,
    ToolBatch,
    ToolCall,
    ToolResult,
)

# ============================================================================
# adapter.py gaps: lines 26, 31, 36, 50, 55, 60, 65, 70, 118, 136, 204, 208, 216
# ============================================================================


# Abstract method bodies in SessionEngineAdapter (lines 26, 31, 36, 50, 55, 60, 65, 70)
# are not coverable without a concrete implementation that overrides them.
# These are documentation-only pass statements in abstract methods.
# Accepting this coverage gap as it provides no testing value.


def test_lease_already_held() -> None:
    """Cover line 118: return False when lease already held."""
    adapter = FakeEngineAdapter()
    assert adapter.acquire_lease() is True
    assert adapter.acquire_lease() is False  # Line 118
    adapter.release_lease()


def test_generate_without_lease() -> None:
    """Cover line 136: raise GenerationError without lease."""
    adapter = FakeEngineAdapter()
    with pytest.raises(GenerationError, match="Generation attempted without lease"):
        adapter.generate([1, 2, 3], 10, 0.0, 1.0, 42)


def test_adapter_properties() -> None:
    """Cover lines 204, 208, 216: reset_count, save_count, load_count, lease_held properties."""
    adapter = FakeEngineAdapter()

    # Test reset_count property (line 204)
    assert adapter.reset_count == 0
    adapter.reset()
    assert adapter.reset_count == 1

    # Test save_count property (line 208)
    assert adapter.save_count == 0
    adapter.save_kv("/tmp/test_kv")
    assert adapter.save_count == 1

    # Test load_count property (line 216)
    assert adapter.load_count == 0
    adapter.load_kv("/tmp/test_kv")
    assert adapter.load_count == 1

    # Test lease_held property
    assert adapter.lease_held is False
    adapter.acquire_lease()
    assert adapter.lease_held is True


# ============================================================================
# checkpoint.py gaps: lines 208, 225, 231, 238, 244
# ============================================================================


def test_checkpoint_load_missing_fields() -> None:
    """Cover line 225: load raises when checkpoint missing required fields."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(checkpoint_dir=tmpdir)

        # Write a corrupted checkpoint file directly in the checkpoint_dir
        checkpoint_path = os.path.join(tmpdir, "test-session.json")
        with open(checkpoint_path, "w") as f:
            json.dump({"foo": "bar"}, f)  # Missing manifest and events

        with pytest.raises(InvalidStateError, match="Checkpoint missing required fields"):
            manager.load("test-session")


def test_checkpoint_load_manifest_verification_failure() -> None:
    """Cover line 231: load raises when manifest verification fails."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(checkpoint_dir=tmpdir)

        # Create a valid checkpoint first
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
        manifest = SessionManifest(
            version="1.0",
            session_id="test-session",
            identity_fingerprint=identity.fingerprint(),
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
            state="ready",
            revision=1,
            event_count=0,
            events_checksum="abc123",
            kv_boundary=10,
            pending_tool_batch=None,
            token_ledger_state=None,
            timestamp=1234567890.0,
        )

        # Write checkpoint with tampered manifest (no checksum computed)
        checkpoint_path = os.path.join(tmpdir, "test-session.json")
        with open(checkpoint_path, "w") as f:
            json.dump(
                {
                    "manifest": manifest.to_dict(),
                    "events": [],
                },
                f,
            )

        with pytest.raises(InvalidStateError, match="Manifest verification failed"):
            manager.load("test-session")


def test_checkpoint_load_events_checksum_mismatch() -> None:
    """Cover line 238: load raises when events checksum doesn't match."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(checkpoint_dir=tmpdir)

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
        manifest = SessionManifest(
            version="1.0",
            session_id="test-session",
            identity_fingerprint=identity.fingerprint(),
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
            state="ready",
            revision=1,
            event_count=0,
            events_checksum="wrong_checksum",  # Wrong checksum
            kv_boundary=10,
            pending_tool_batch=None,
            token_ledger_state=None,
            timestamp=1234567890.0,
        )

        # Compute manifest checksum so manifest verification passes
        from session.checkpoint import _compute_manifest_checksum

        manifest.checksum = _compute_manifest_checksum(manifest.__dict__)

        checkpoint_path = os.path.join(tmpdir, "test-session.json")
        with open(checkpoint_path, "w") as f:
            json.dump(
                {
                    "manifest": manifest.to_dict(),
                    "events": [],
                },
                f,
            )

        with pytest.raises(InvalidStateError, match="Events checksum mismatch"):
            manager.load("test-session")


def test_checkpoint_load_identity_mismatch() -> None:
    """Cover line 244: load raises when identity doesn't match."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(checkpoint_dir=tmpdir)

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
        manifest = SessionManifest(
            version="1.0",
            session_id="test-session",
            identity_fingerprint=identity.fingerprint(),
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
            state="ready",
            revision=1,
            event_count=0,
            events_checksum="abc123",
            kv_boundary=10,
            pending_tool_batch=None,
            token_ledger_state=None,
            timestamp=1234567890.0,
        )

        # Compute manifest and events checksums so verification passes
        from session.checkpoint import _compute_events_checksum, _compute_manifest_checksum

        events_data: list[dict[str, object]] = []
        manifest.events_checksum = _compute_events_checksum(events_data)
        manifest.checksum = _compute_manifest_checksum(manifest.__dict__)

        checkpoint_path = os.path.join(tmpdir, "test-session.json")
        with open(checkpoint_path, "w") as f:
            json.dump(
                {
                    "manifest": manifest.to_dict(),
                    "events": events_data,
                },
                f,
            )

        # Try to load with a different identity
        other_identity = SessionIdentity(
            session_id="other-session",
            schema_version="1.0",
            model_hash="xyz789",
            tokenizer_hash="uvw012",
            template_id="template-2",
            system_instruction_hash="mno345",
            tool_registry_hash="pqr678",
            kv_format="q4_0",
            context_capacity=8192,
        )

        with pytest.raises(InvalidStateError, match="Identity mismatch"):
            manager.load("test-session", expected_identity=other_identity)


# ============================================================================
# ledger.py gaps: lines 88, 107-121, 136, 139
# ============================================================================


def test_ledger_reconstruct_messages_with_up_to() -> None:
    """Cover line 88: reconstruct_messages with up_to parameter."""
    ledger = EventLedger()

    # Add some events using append() method
    ledger.append(EventKind.USER_MESSAGE, {"text": "hello"}, Revision(number=0))
    ledger.append(EventKind.ASSISTANT_MESSAGE, {"text": "hi"}, Revision(number=0))

    # Reconstruct with up_to
    revision = Revision(number=0)
    messages = ledger.reconstruct_messages(up_to=revision)
    assert len(messages) == 1
    assert messages[0]["role"] == "user"


def test_ledger_reconstruct_messages_with_tool_calls() -> None:
    """Cover lines 107-121: assistant tool_calls and TOOL_RESULT results list."""
    ledger = EventLedger()

    # Add assistant message with tool_calls
    ledger.append(
        EventKind.ASSISTANT_MESSAGE,
        {
            "text": "calling tools",
            "tool_calls": [{"id": "call1", "name": "get_weather", "arguments": {}}],
        },
        Revision(number=0),
    )

    # Add TOOL_RESULT with results list
    ledger.append(
        EventKind.TOOL_RESULT,
        {
            "results": [
                {"call_id": "call1", "output": "sunny"},
            ]
        },
        Revision(number=0),
    )

    messages = ledger.reconstruct_messages()
    assert len(messages) == 2
    assert messages[0]["role"] == "assistant"
    assert "tool_calls" in messages[0]
    assert messages[1]["role"] == "tool"
    assert messages[1]["tool_call_id"] == "call1"


def test_ledger_verify_integrity_sequence_mismatch() -> None:
    """Cover line 136: verify_integrity detects sequence mismatch."""
    ledger = EventLedger()

    # Append event normally, then manually corrupt the sequence
    ledger.append(EventKind.USER_MESSAGE, {"text": "hello"}, Revision(number=0))

    # Corrupt the sequence by replacing the event with a corrupted copy
    from dataclasses import replace

    corrupted_event = replace(ledger._events[0], sequence=999)
    ledger._events[0] = corrupted_event

    errors = ledger.verify_integrity()
    assert len(errors) == 1
    assert "sequence mismatch" in errors[0]


def test_ledger_verify_integrity_content_hash_mismatch() -> None:
    """Cover line 139: verify_integrity detects content hash mismatch."""
    ledger = EventLedger()

    # Append event normally, then manually corrupt the hash
    ledger.append(EventKind.USER_MESSAGE, {"text": "hello"}, Revision(number=0))

    # Corrupt the content hash by replacing the event with a corrupted copy
    from dataclasses import replace

    corrupted_event = replace(ledger._events[0], content_hash="wrong_hash")
    ledger._events[0] = corrupted_event

    errors = ledger.verify_integrity()
    assert len(errors) == 1
    assert "content hash mismatch" in errors[0]


# ============================================================================
# state.py gaps: lines 99-100, 171, 204, 213
# ============================================================================


def test_state_pending_tool_batch_property() -> None:
    """Cover lines 99-100: pending_tool_batch property."""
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
    state = SessionState_(identity=identity)

    # Initially None
    assert state.pending_tool_batch is None

    # Set a batch
    batch = ToolBatch(
        parent_revision=Revision(number=0),
        calls=[],
        results={},
        committed=False,
    )
    state._pending_tool_batch = batch

    assert state.pending_tool_batch is batch


def test_state_kv_boundary_cannot_decrease() -> None:
    """Cover line 171: KV boundary cannot decrease."""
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
    state = SessionState_(identity=identity)

    # Set initial boundary
    state.advance_kv_boundary(100)

    # Try to decrease
    with pytest.raises(InvalidStateError, match="KV boundary cannot decrease"):
        state.advance_kv_boundary(50)


def test_state_restore_identity_mismatch() -> None:
    """Cover line 204: restore_from_snapshot raises when identity doesn't match."""
    identity1 = SessionIdentity(
        session_id="session1",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    identity2 = SessionIdentity(
        session_id="session2",
        schema_version="1.0",
        model_hash="xyz789",
        tokenizer_hash="uvw012",
        template_id="template-2",
        system_instruction_hash="mno345",
        tool_registry_hash="pqr678",
        kv_format="q4_0",
        context_capacity=8192,
    )

    state1 = SessionState_(identity=identity1)
    state2 = SessionState_(identity=identity2)

    # Create snapshot from state1
    snapshot = state1.snapshot()

    # Try to restore into state2 (different identity)
    with pytest.raises(InvalidStateError, match="Cannot restore: identity mismatch"):
        state2.restore_from_snapshot(snapshot)


def test_state_restore_checksum_mismatch() -> None:
    """Cover line 213: restore_from_snapshot raises when checksum doesn't match."""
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
    state = SessionState_(identity=identity)

    # Create snapshot
    snapshot = state.snapshot()

    # Tamper with checksum
    snapshot.checksum = "wrong_checksum"

    # Try to restore
    with pytest.raises(InvalidStateError, match="Cannot restore: checksum mismatch"):
        state.restore_from_snapshot(snapshot)


# ============================================================================
# tool_batch.py gaps: lines 82, 84, 98, 154, 172, 183, 185-186, 199, 203, 213
# ============================================================================


def test_tool_batch_transaction_unknown_call_id() -> None:
    """Cover line 82: add_result raises for unknown call_id."""
    batch = ToolBatchTransaction(
        batch_id="batch1",
        assistant_message_id="msg1",
        pending_calls=[],
    )

    result = ToolResult(call_id="unknown", output="test")

    with pytest.raises(InvalidStateError, match="Unknown call_id"):
        batch.add_result(result)


def test_tool_batch_transaction_duplicate_result() -> None:
    """Cover line 84: add_result raises for duplicate result."""
    call = ToolCall(call_id="call1", name="test", arguments={}, declared_order=0)
    pending = PendingToolCall.from_tool_call(call, 0)

    batch = ToolBatchTransaction(
        batch_id="batch1",
        assistant_message_id="msg1",
        pending_calls=[pending],
    )

    result1 = ToolResult(call_id="call1", output="result1")
    result2 = ToolResult(call_id="call1", output="result2")

    batch.add_result(result1)

    with pytest.raises(InvalidStateError, match="Duplicate result"):
        batch.add_result(result2)


def test_tool_batch_transaction_get_ordered_results() -> None:
    """Cover line 98: get_ordered_results returns results in declared order."""
    call1 = ToolCall(call_id="call1", name="test1", arguments={}, declared_order=0)
    call2 = ToolCall(call_id="call2", name="test2", arguments={}, declared_order=1)
    pending1 = PendingToolCall.from_tool_call(call1, 0)
    pending2 = PendingToolCall.from_tool_call(call2, 1)

    batch = ToolBatchTransaction(
        batch_id="batch1",
        assistant_message_id="msg1",
        pending_calls=[pending1, pending2],
    )

    # Add results in reverse order
    result2 = ToolResult(call_id="call2", output="result2")
    result1 = ToolResult(call_id="call1", output="result1")

    batch.add_result(result2)
    batch.add_result(result1)

    ordered = batch.get_ordered_results()
    assert len(ordered) == 2
    assert ordered[0].call_id == "call1"
    assert ordered[1].call_id == "call2"


def test_tool_batch_manager_begin_batch_already_active() -> None:
    """Cover line 154: begin_batch raises when batch already active."""
    manager = ToolBatchManager()

    call = ToolCall(call_id="call1", name="test", arguments={}, declared_order=0)
    manager.begin_batch("msg1", [call])

    with pytest.raises(InvalidStateError, match="Cannot begin new batch while one is active"):
        manager.begin_batch("msg2", [call])


def test_tool_batch_manager_add_result_no_active_batch() -> None:
    """Cover line 172: add_result raises when no active batch."""
    manager = ToolBatchManager()

    result = ToolResult(call_id="call1", output="test")

    with pytest.raises(InvalidStateError, match="No active tool batch"):
        manager.add_result(result)


def test_tool_batch_manager_commit_batch_no_active_batch() -> None:
    """Cover line 183: commit_batch raises when no active batch."""
    manager = ToolBatchManager()

    with pytest.raises(InvalidStateError, match="No active tool batch"):
        manager.commit_batch()


def test_tool_batch_manager_commit_batch_incomplete() -> None:
    """Cover lines 185-186: commit_batch raises when batch incomplete."""
    manager = ToolBatchManager()

    call = ToolCall(call_id="call1", name="test", arguments={}, declared_order=0)
    manager.begin_batch("msg1", [call])

    with pytest.raises(InvalidStateError, match="Batch incomplete"):
        manager.commit_batch()


def test_tool_batch_manager_peek_batch() -> None:
    """Cover line 199: peek_batch returns active batch."""
    manager = ToolBatchManager()

    assert manager.peek_batch() is None

    call = ToolCall(call_id="call1", name="test", arguments={}, declared_order=0)
    batch = manager.begin_batch("msg1", [call])

    assert manager.peek_batch() is batch


def test_tool_batch_manager_restore_batch() -> None:
    """Cover line 203: restore_batch sets active batch."""
    manager = ToolBatchManager()

    call = ToolCall(call_id="call1", name="test", arguments={}, declared_order=0)
    batch = manager.begin_batch("msg1", [call])

    manager.cancel_batch()
    assert manager.peek_batch() is None

    manager.restore_batch(batch)
    assert manager.peek_batch() is batch


def test_tool_batch_manager_get_missing_calls() -> None:
    """Cover line 213: get_missing_calls returns missing call IDs."""
    manager = ToolBatchManager()

    call1 = ToolCall(call_id="call1", name="test1", arguments={}, declared_order=0)
    call2 = ToolCall(call_id="call2", name="test2", arguments={}, declared_order=1)
    manager.begin_batch("msg1", [call1, call2])

    result = ToolResult(call_id="call1", output="result1")
    manager.add_result(result)

    missing = manager.get_missing_calls()
    assert missing == ["call2"]


# ============================================================================
# transactions.py gaps: lines 64, 119-125, 149-151, 156
# ============================================================================


def test_transaction_manager_idempotency_conflict() -> None:
    """Cover line 64: check_idempotency raises on payload mismatch."""
    manager = TransactionManager()

    payload1 = {"key": "value1"}
    payload2 = {"key": "value2"}

    # Create operation with first payload
    op1 = Operation(
        operation_id="op1",
        session_id="session1",
        idempotency_key="key1",
        expected_revision=Revision(number=0),
        kind=EventKind.USER_MESSAGE,
        payload=payload1,
    )
    manager.begin_operation(op1)

    # Try to reuse key with different payload using check_idempotency
    with pytest.raises(IdempotencyConflictError, match="reused with different payload"):
        manager.check_idempotency("key1", payload2)


def test_transaction_manager_evict_oldest() -> None:
    """Cover lines 119-125: _evict_oldest removes oldest records."""
    manager = TransactionManager(max_records=2)

    # Add 3 operations
    op1 = Operation(
        operation_id="op1",
        session_id="session1",
        idempotency_key="key1",
        expected_revision=Revision(number=0),
        kind=EventKind.USER_MESSAGE,
        payload={"data": 1},
    )
    manager.begin_operation(op1)
    time.sleep(0.01)

    op2 = Operation(
        operation_id="op2",
        session_id="session1",
        idempotency_key="key2",
        expected_revision=Revision(number=0),
        kind=EventKind.USER_MESSAGE,
        payload={"data": 2},
    )
    manager.begin_operation(op2)
    time.sleep(0.01)

    op3 = Operation(
        operation_id="op3",
        session_id="session1",
        idempotency_key="key3",
        expected_revision=Revision(number=0),
        kind=EventKind.USER_MESSAGE,
        payload={"data": 3},
    )
    manager.begin_operation(op3)

    # Should have evicted oldest (key1)
    assert manager.get_record("key1") is None
    assert manager.get_record("key2") is not None
    assert manager.get_record("key3") is not None


def test_transaction_new_id() -> None:
    """Cover lines 149-151: Transaction.new_id generates unique IDs."""
    id1 = Transaction.new_id()
    id2 = Transaction.new_id()

    assert id1.startswith("txn_")
    assert id2.startswith("txn_")
    assert id1 != id2


def test_transaction_add_mutation_after_commit() -> None:
    """Cover line 156: add_mutation raises after commit."""
    txn = Transaction(
        transaction_id="txn1",
        session_id="session1",
        expected_revision=Revision(number=0),
    )

    txn.commit()

    with pytest.raises(RuntimeError, match="Cannot add mutation to committed transaction"):
        txn.add_mutation({"key": "value"})


# ============================================================================
# types.py gaps: lines 80, 192, 206, 219, 227
# ============================================================================


def test_session_identity_new_session_id() -> None:
    """Cover line 80: SessionIdentity.new_session_id generates unique IDs."""
    id1 = SessionIdentity.new_session_id()
    id2 = SessionIdentity.new_session_id()

    assert id1.startswith("sess_")
    assert id2.startswith("sess_")
    assert id1 != id2


def test_tool_call_new_id() -> None:
    """Cover line 192: ToolCall.new_id generates unique IDs."""
    id1 = ToolCall.new_id()
    id2 = ToolCall.new_id()

    assert id1.startswith("call_")
    assert id2.startswith("call_")
    assert id1 != id2


def test_tool_result_new_id() -> None:
    """Cover line 206: ToolResult.new_id generates unique IDs."""
    id1 = ToolResult.new_id()
    id2 = ToolResult.new_id()

    assert id1.startswith("res_")
    assert id2.startswith("res_")
    assert id1 != id2


def test_tool_batch_is_complete() -> None:
    """Cover line 219: ToolBatch.is_complete checks all calls have results."""
    call1 = ToolCall(call_id="call1", name="test1", arguments={}, declared_order=0)
    call2 = ToolCall(call_id="call2", name="test2", arguments={}, declared_order=1)

    batch = ToolBatch(
        parent_revision=Revision(number=0),
        calls=[call1, call2],
        results={},
    )

    assert not batch.is_complete()

    batch.results["call1"] = ToolResult(call_id="call1", output="result1")
    assert not batch.is_complete()

    batch.results["call2"] = ToolResult(call_id="call2", output="result2")
    assert batch.is_complete()


def test_tool_batch_validate_results() -> None:
    """Cover line 227: ToolBatch.validate_results checks for unknown/missing results."""
    call1 = ToolCall(call_id="call1", name="test1", arguments={}, declared_order=0)
    call2 = ToolCall(call_id="call2", name="test2", arguments={}, declared_order=1)

    batch = ToolBatch(
        parent_revision=Revision(number=0),
        calls=[call1, call2],
        results={},
    )

    # Add unknown result
    batch.results["unknown"] = ToolResult(call_id="unknown", output="test")

    errors = batch.validate_results()
    assert len(errors) == 2
    assert any("Unknown call IDs" in e for e in errors)
    assert any("Missing results" in e for e in errors)


# ============================================================================
# engine_adapter.py gaps: lines 254, 266
# ============================================================================


def test_server_engine_adapter_save_kv_placeholder() -> None:
    """Cover line 254: save_kv placeholder method."""

    # ServerEngineAdapter requires pool, model_path, tokenizer_path, context_capacity
    class MockPool:
        pass

    adapter = ServerEngineAdapter(
        pool=MockPool(),
        model_path="/tmp/model",
        tokenizer_path="/tmp/tokenizer",
        context_capacity=4096,
    )
    # save_kv is a placeholder that does nothing
    adapter.save_kv("/tmp/test")
    # No assertion needed, just covering the line


def test_server_engine_adapter_load_kv_placeholder() -> None:
    """Cover line 266: load_kv placeholder method."""

    class MockPool:
        pass

    adapter = ServerEngineAdapter(
        pool=MockPool(),
        model_path="/tmp/model",
        tokenizer_path="/tmp/tokenizer",
        context_capacity=4096,
    )
    # load_kv is a placeholder that does nothing
    adapter.load_kv("/tmp/test")
    # No assertion needed, just covering the line
