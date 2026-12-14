"""Behavior tests for session coordinator, transactions, tool batches,
context budget, prompt ledger, and engine adapter.

Covers the core session modules with real behavior tests, not smoke tests.
"""

import sys
import time
from pathlib import Path

import pytest

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from session.adapter import FakeEngineAdapter
from session.context_budget import (
    AgentProfile,
    ContextBudget,
    ContextBudgetManager,
    ProfileName,
)
from session.coordinator import SessionCoordinator
from session.engine_adapter import ServerEngineAdapter
from session.ledger import EventLedger
from session.prompt_ledger import SegmentIdentity, TokenLedger, build_prompt_segments
from session.tool_batch import ToolBatchManager
from session.transactions import TransactionManager
from session.types import (
    EventKind,
    GenerationError,
    GenerationResult,
    IdempotencyConflictError,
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


def make_identity(session_id: str = "test-session") -> SessionIdentity:
    """Create a test session identity."""
    return SessionIdentity(
        session_id=session_id,
        schema_version="1.0",
        model_hash="test-model",
        tokenizer_hash="test-tokenizer",
        template_id="default",
        system_instruction_hash="test-system",
        tool_registry_hash="test-tools",
        kv_format="fp16",
        context_capacity=4096,
    )


class TestCoordinatorLifecycle:
    """Test coordinator start/stop lifecycle."""

    def test_start_marks_ready(self):
        """Test that start() transitions state to READY."""
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(make_identity(), adapter)
        assert coord.state == SessionState.CREATED
        coord.start()
        assert coord.state == SessionState.READY
        coord.stop()

    def test_stop_marks_closed(self):
        """Test that stop() transitions state to CLOSED."""
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()
        coord.stop()
        assert coord.state == SessionState.CLOSED

    def test_properties(self):
        """Test identity, revision, events, queue_length properties."""
        adapter = FakeEngineAdapter()
        identity = make_identity()
        coord = SessionCoordinator(identity, adapter)
        assert coord.identity == identity
        assert coord.revision == Revision(0)
        assert coord.events == []
        assert coord.queue_length == 0


class TestCoordinatorGeneration:
    """Test generation flow through coordinator."""

    def test_submit_and_complete_generation(self):
        """Test full generation flow: submit -> queue -> generate -> complete."""
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        op = coord.submit_user_message("Hello", Revision(0), "key-1")
        assert op.status == OperationStatus.QUEUED
        assert coord.queue_length == 1

        # Wait for completion
        result = coord.wait_for_operation(op.operation_id, timeout=5.0)
        assert result is not None
        assert result.status == OperationStatus.COMPLETED
        assert result.result is not None
        assert "text" in result.result
        assert coord.state == SessionState.READY
        coord.stop()

    def test_generation_failure_marks_failed(self):
        """Test that generation error marks session FAILED."""
        adapter = FakeEngineAdapter()
        adapter.set_next_error(GenerationError("Test error"))
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        op = coord.submit_user_message("Hello", Revision(0), "key-1")
        result = coord.wait_for_operation(op.operation_id, timeout=5.0)
        assert result is not None
        assert result.status == OperationStatus.FAILED
        assert result.error == "Test error"
        assert coord.state == SessionState.FAILED
        coord.stop()

    def test_generation_cancellation(self):
        """Test that cancellation stops generation."""
        adapter = FakeEngineAdapter()
        adapter.set_generation_delay(0.5)
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        op = coord.submit_user_message("Hello", Revision(0), "key-1")
        time.sleep(0.1)  # Let generation start
        assert coord.cancel_operation(op.operation_id) is True

        result = coord.wait_for_operation(op.operation_id, timeout=5.0)
        assert result is not None
        assert result.status == OperationStatus.CANCELLED
        coord.stop()

    def test_stale_revision_rejected(self):
        """Test that stale revision is rejected."""
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        with pytest.raises(StaleRevisionError):
            coord.submit_user_message("Hello", Revision(99), "key-1")
        coord.stop()

    def test_queue_capacity_enforced(self):
        """Test that queue capacity is enforced."""
        adapter = FakeEngineAdapter()
        adapter.set_generation_delay(0.5)  # Block generation briefly
        coord = SessionCoordinator(make_identity(), adapter, queue_capacity=2)
        coord.start()

        # Submit one message and wait until the worker picks it up (queue
        # drains), so the worker is blocked in generation and the queue
        # holds only newly submitted operations.
        coord.submit_user_message("Msg 1", Revision(0), "key-1")
        deadline = time.time() + 5.0
        while coord.queue_length > 0 and time.time() < deadline:
            time.sleep(0.01)
        assert coord.queue_length == 0

        coord.submit_user_message("Msg 2", Revision(0), "key-2")
        coord.submit_user_message("Msg 3", Revision(0), "key-3")

        with pytest.raises(QueueFullError):
            coord.submit_user_message("Msg 4", Revision(0), "key-4")
        coord.stop()

    def test_idempotency_same_payload(self):
        """Test that same idempotency key with same payload returns same op."""
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        op1 = coord.submit_user_message("Hello", Revision(0), "key-1")
        op2 = coord.submit_user_message("Hello", Revision(0), "key-1")
        assert op1.operation_id == op2.operation_id
        coord.stop()

    def test_idempotency_conflict(self):
        """Test that same idempotency key with different payload raises conflict."""
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        coord.submit_user_message("Hello", Revision(0), "key-1")
        with pytest.raises(IdempotencyConflictError):
            coord.submit_user_message("Different", Revision(0), "key-1")
        coord.stop()


class TestCoordinatorToolFlow:
    """Test tool call flow through coordinator."""

    def test_tool_call_flow(self):
        """Test complete tool call flow: generate -> tool_calls -> results -> continue."""
        adapter = FakeEngineAdapter()
        tool_call = ToolCall(
            call_id="call-1",
            name="get_weather",
            arguments={"city": "NYC"},
            declared_order=0,
        )
        adapter.set_next_result(
            GenerationResult(
                text="",
                finish_reason="tool_calls",
                n_tokens=5,
                n_cached=0,
                tool_calls=[tool_call],
            )
        )
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        # First generation returns tool calls
        op1 = coord.submit_user_message("Weather?", Revision(0), "key-1")
        coord.wait_for_operation(op1.operation_id, timeout=5.0)
        assert coord.state == SessionState.AWAITING_TOOLS
        assert coord.has_pending_tool_batch is True
        assert coord.get_pending_tool_calls() == ["call-1"]

        # Add tool result
        result = ToolResult(call_id="call-1", output="Sunny")
        assert coord.add_tool_result(result) is True

        # Commit tool batch
        op2 = coord.commit_tool_batch(Revision(2), "key-2")
        coord.wait_for_operation(op2.operation_id, timeout=5.0)
        assert coord.state == SessionState.READY
        coord.stop()

    def test_tool_result_without_batch_rejected(self):
        """Test that tool results without active batch are rejected."""
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        with pytest.raises(InvalidStateError):
            coord.submit_tool_results(
                [ToolResult(call_id="call-1", output="test")],
                Revision(0),
                "key-1",
            )
        coord.stop()

    def test_commit_incomplete_batch_rejected(self):
        """Test that committing incomplete batch is rejected."""
        adapter = FakeEngineAdapter()
        tool_call = ToolCall(call_id="call-1", name="test", arguments={}, declared_order=0)
        adapter.set_next_result(
            GenerationResult(
                text="",
                finish_reason="tool_calls",
                n_tokens=5,
                n_cached=0,
                tool_calls=[tool_call],
            )
        )
        coord = SessionCoordinator(make_identity(), adapter)
        coord.start()

        op = coord.submit_user_message("Test", Revision(0), "key-1")
        coord.wait_for_operation(op.operation_id, timeout=5.0)

        with pytest.raises(InvalidStateError):
            coord.commit_tool_batch(Revision(2), "key-2")
        coord.stop()


class TestTransactionManager:
    """Test TransactionManager idempotency and tracking."""

    def test_begin_and_update(self):
        """Test beginning and updating operations."""
        tm = TransactionManager()
        from session.types import Operation

        op = Operation(
            operation_id="op-1",
            session_id="sess-1",
            idempotency_key="key-1",
            expected_revision=Revision(0),
            kind=EventKind.USER_MESSAGE,
            payload={"text": "test"},
        )
        record = tm.begin_operation(op)
        assert record.status == OperationStatus.QUEUED

        tm.update_operation("key-1", OperationStatus.COMPLETED, result={"text": "done"})
        record = tm.get_record("key-1")
        assert record.status == OperationStatus.COMPLETED
        assert record.result == {"text": "done"}

    def test_idempotency_check(self):
        """Test idempotency checking."""
        tm = TransactionManager()
        assert tm.check_idempotency("key-1", {"text": "test"}) is None

        from session.types import Operation

        op = Operation(
            operation_id="op-1",
            session_id="sess-1",
            idempotency_key="key-1",
            expected_revision=Revision(0),
            kind=EventKind.USER_MESSAGE,
            payload={"text": "test"},
        )
        tm.begin_operation(op)

        record = tm.check_idempotency("key-1", {"text": "test"})
        assert record is not None
        assert record.operation_id == "op-1"

    def test_idempotency_conflict(self):
        """Test idempotency conflict detection."""
        tm = TransactionManager()
        from session.types import Operation

        op = Operation(
            operation_id="op-1",
            session_id="sess-1",
            idempotency_key="key-1",
            expected_revision=Revision(0),
            kind=EventKind.USER_MESSAGE,
            payload={"text": "test"},
        )
        tm.begin_operation(op)

        with pytest.raises(IdempotencyConflictError):
            tm.check_idempotency("key-1", {"text": "different"})

    def test_eviction(self):
        """Test that old records are evicted when over capacity."""
        tm = TransactionManager(max_records=2)
        from session.types import Operation

        for i in range(3):
            op = Operation(
                operation_id=f"op-{i}",
                session_id="sess-1",
                idempotency_key=f"key-{i}",
                expected_revision=Revision(0),
                kind=EventKind.USER_MESSAGE,
                payload={"text": f"test-{i}"},
            )
            tm.begin_operation(op)
            time.sleep(0.01)  # Ensure different created_at

        # Oldest record should be evicted
        assert tm.get_record("key-0") is None
        assert tm.get_record("key-2") is not None

    def test_clear(self):
        """Test clearing all records."""
        tm = TransactionManager()
        from session.types import Operation

        op = Operation(
            operation_id="op-1",
            session_id="sess-1",
            idempotency_key="key-1",
            expected_revision=Revision(0),
            kind=EventKind.USER_MESSAGE,
            payload={"text": "test"},
        )
        tm.begin_operation(op)
        tm.clear()
        assert tm.get_record("key-1") is None


class TestToolBatchManager:
    """Test ToolBatchManager batch lifecycle."""

    def test_begin_and_complete_batch(self):
        """Test beginning and completing a batch."""
        tbm = ToolBatchManager()
        calls = [
            ToolCall(call_id="call-1", name="test1", arguments={}, declared_order=0),
            ToolCall(call_id="call-2", name="test2", arguments={}, declared_order=1),
        ]
        batch = tbm.begin_batch("msg-1", calls)
        assert tbm.has_active_batch is True
        assert batch.is_complete is False

        tbm.add_result(ToolResult(call_id="call-1", output="r1"))
        assert batch.is_complete is False
        assert tbm.get_missing_calls() == ["call-2"]

        tbm.add_result(ToolResult(call_id="call-2", output="r2"))
        assert batch.is_complete is True
        assert tbm.get_missing_calls() == []

        results = tbm.commit_batch()
        assert len(results) == 2
        assert tbm.has_active_batch is False

    def test_duplicate_result_rejected(self):
        """Test that duplicate results are rejected."""
        tbm = ToolBatchManager()
        calls = [ToolCall(call_id="call-1", name="test", arguments={}, declared_order=0)]
        tbm.begin_batch("msg-1", calls)

        tbm.add_result(ToolResult(call_id="call-1", output="r1"))
        with pytest.raises(InvalidStateError):
            tbm.add_result(ToolResult(call_id="call-1", output="r2"))

    def test_unknown_call_id_rejected(self):
        """Test that unknown call_id is rejected."""
        tbm = ToolBatchManager()
        calls = [ToolCall(call_id="call-1", name="test", arguments={}, declared_order=0)]
        tbm.begin_batch("msg-1", calls)

        with pytest.raises(InvalidStateError):
            tbm.add_result(ToolResult(call_id="call-unknown", output="r1"))

    def test_commit_incomplete_rejected(self):
        """Test that committing incomplete batch is rejected."""
        tbm = ToolBatchManager()
        calls = [ToolCall(call_id="call-1", name="test", arguments={}, declared_order=0)]
        tbm.begin_batch("msg-1", calls)

        with pytest.raises(InvalidStateError):
            tbm.commit_batch()

    def test_cancel_batch(self):
        """Test cancelling a batch."""
        tbm = ToolBatchManager()
        calls = [ToolCall(call_id="call-1", name="test", arguments={}, declared_order=0)]
        tbm.begin_batch("msg-1", calls)
        tbm.cancel_batch()
        assert tbm.has_active_batch is False

    def test_ordered_results(self):
        """Test that results are returned in declared order."""
        tbm = ToolBatchManager()
        calls = [
            ToolCall(call_id="call-1", name="test1", arguments={}, declared_order=0),
            ToolCall(call_id="call-2", name="test2", arguments={}, declared_order=1),
        ]
        tbm.begin_batch("msg-1", calls)

        # Add in reverse order
        tbm.add_result(ToolResult(call_id="call-2", output="r2"))
        tbm.add_result(ToolResult(call_id="call-1", output="r1"))

        results = tbm.commit_batch()
        assert results[0].call_id == "call-1"
        assert results[1].call_id == "call-2"


class TestContextBudget:
    """Test context budget accounting."""

    def test_fast_profile(self):
        """Test fast profile configuration."""
        profile = AgentProfile.fast(context_capacity=4096)
        assert profile.name == ProfileName.FAST
        assert profile.max_output_tokens == 512
        assert profile.working_context_budget == 4096 - 1024

    def test_quality_profile(self):
        """Test quality profile configuration."""
        profile = AgentProfile.quality(context_capacity=4096)
        assert profile.name == ProfileName.QUALITY
        assert profile.max_output_tokens == 2048
        assert profile.enable_thinking is True

    def test_budget_accounting(self):
        """Test budget token accounting."""
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=3072,
            output_reserved=512,
        )
        assert budget.used_tokens == 0
        assert budget.available_tokens == 3072

        budget.system_prefix_tokens = 100
        budget.conversation_tokens = 200
        assert budget.used_tokens == 300
        assert budget.available_tokens == 2772

    def test_can_fit(self):
        """Test can_fit check."""
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=100,
            output_reserved=0,
        )
        budget.conversation_tokens = 50
        assert budget.can_fit(50) is True
        assert budget.can_fit(51) is False
        assert budget.would_exceed(51) is True

    def test_utilization(self):
        """Test utilization calculation."""
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=100,
            output_reserved=0,
        )
        budget.conversation_tokens = 50
        assert budget.utilization() == 0.5

    def test_manager(self):
        """Test ContextBudgetManager."""
        profile = AgentProfile.fast(context_capacity=4096)
        mgr = ContextBudgetManager(4096, profile)

        mgr.set_system_prefix_tokens(100)
        mgr.add_conversation_tokens(200)
        assert mgr.budget.used_tokens == 300
        assert mgr.can_fit(100) is True

        mgr.add_conversation_tokens(3000)
        assert mgr.needs_compaction(threshold=0.9) is True


class TestTokenLedger:
    """Test TokenLedger incremental prompt construction."""

    def test_append_and_retrieve(self):
        """Test appending segments and retrieving tokens."""
        identity = SegmentIdentity(
            tokenizer_hash="tok-1",
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        ledger = TokenLedger(identity, tokenize_fn=lambda s: [ord(c) for c in s])

        ledger.append_segment("system", "Hello")
        ledger.append_segment("user", "World")

        assert ledger.total_tokens == 10
        assert len(ledger.segments) == 2
        assert ledger.get_all_token_ids() == [ord(c) for c in "HelloWorld"]

    def test_get_tokens_up_to(self):
        """Test getting tokens up to a segment."""
        identity = SegmentIdentity(
            tokenizer_hash="tok-1",
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        ledger = TokenLedger(identity, tokenize_fn=lambda s: [ord(c) for c in s])

        ledger.append_segment("system", "AB")
        ledger.append_segment("user", "CD")
        ledger.append_segment("assistant", "EF")

        assert ledger.get_tokens_up_to(1) == [ord(c) for c in "ABCD"]

    def test_invalidate_from(self):
        """Test invalidating segments from an index."""
        identity = SegmentIdentity(
            tokenizer_hash="tok-1",
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        ledger = TokenLedger(identity, tokenize_fn=lambda s: [ord(c) for c in s])

        ledger.append_segment("system", "AB")
        ledger.append_segment("user", "CD")
        ledger.append_segment("assistant", "EF")

        ledger.invalidate_from(1)
        assert len(ledger.segments) == 1
        assert ledger.total_tokens == 2

    def test_kv_boundary_cannot_decrease(self):
        """Test that KV boundary cannot decrease."""
        identity = SegmentIdentity(
            tokenizer_hash="tok-1",
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        ledger = TokenLedger(identity, tokenize_fn=lambda s: [ord(c) for c in s])

        ledger.kv_boundary = 10
        with pytest.raises(ValueError):
            ledger.kv_boundary = 5

    def test_identity_verification(self):
        """Test identity verification."""
        identity1 = SegmentIdentity(
            tokenizer_hash="tok-1",
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        identity2 = SegmentIdentity(
            tokenizer_hash="tok-2",  # Different
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        ledger = TokenLedger(identity1, tokenize_fn=lambda s: [ord(c) for c in s])

        assert ledger.verify_identity(identity1) is True
        assert ledger.verify_identity(identity2) is False

    def test_export_import(self):
        """Test state export and import."""
        identity = SegmentIdentity(
            tokenizer_hash="tok-1",
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        ledger = TokenLedger(identity, tokenize_fn=lambda s: [ord(c) for c in s])
        ledger.append_segment("system", "Hello")
        ledger.kv_boundary = 5

        state = ledger.export_state()
        assert state["total_tokens"] == 5
        assert state["kv_boundary"] == 5

        # Import into new ledger
        ledger2 = TokenLedger(identity, tokenize_fn=lambda s: [ord(c) for c in s])
        ledger2.import_state(state)
        assert ledger2.total_tokens == 5
        assert ledger2.kv_boundary == 5

    def test_import_identity_mismatch(self):
        """Test that import with different identity raises error."""
        identity1 = SegmentIdentity(
            tokenizer_hash="tok-1",
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        identity2 = SegmentIdentity(
            tokenizer_hash="tok-2",
            template_id="tpl-1",
            system_instruction_hash="sys-1",
            tool_registry_hash="tools-1",
        )
        ledger1 = TokenLedger(identity1, tokenize_fn=lambda s: [ord(c) for c in s])
        ledger1.append_segment("system", "Hello")
        state = ledger1.export_state()

        ledger2 = TokenLedger(identity2, tokenize_fn=lambda s: [ord(c) for c in s])
        with pytest.raises(ValueError):
            ledger2.import_state(state)

    def test_build_prompt_segments(self):
        """Test building prompt segments from messages."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        segments = build_prompt_segments(messages, system_instruction="You are helpful")

        assert len(segments) == 3
        assert segments[0] == ("system", "You are helpful")
        assert segments[1] == ("user", "Hello")
        assert segments[2] == ("assistant", "Hi")


class TestServerEngineAdapter:
    """Test ServerEngineAdapter with mock pool."""

    def test_identity(self):
        """Test identity computation."""
        import tempfile

        with tempfile.NamedTemporaryFile() as f1, tempfile.NamedTemporaryFile() as f2:
            f1.write(b"model data")
            f1.flush()
            f2.write(b"tokenizer data")
            f2.flush()

            adapter = ServerEngineAdapter(
                pool=None,
                model_path=f1.name,
                tokenizer_path=f2.name,
                context_capacity=4096,
            )
            identity = adapter.identity()
            assert identity["kv_format"] == "llama.cpp"
            assert identity["context_capacity"] == 4096
            assert len(identity["model_hash"]) == 16

    def test_lease_management(self):
        """Test lease acquire/release."""
        adapter = ServerEngineAdapter(
            pool=None,
            model_path="/nonexistent",
            tokenizer_path="/nonexistent",
            context_capacity=4096,
        )
        assert adapter.acquire_lease() is True
        assert adapter.acquire_lease() is False  # Already held
        adapter.release_lease()
        assert adapter.acquire_lease() is True  # Can acquire again

    def test_generate_without_lease_raises(self):
        """Test that generation without lease raises error."""
        adapter = ServerEngineAdapter(
            pool=None,
            model_path="/nonexistent",
            tokenizer_path="/nonexistent",
            context_capacity=4096,
        )
        with pytest.raises(GenerationError):
            adapter.generate([1, 2, 3], 10, 0.7, 0.8, 0)

    def test_generate_context_overflow(self):
        """Test that prompt exceeding context raises error."""
        adapter = ServerEngineAdapter(
            pool=None,
            model_path="/nonexistent",
            tokenizer_path="/nonexistent",
            context_capacity=10,
        )
        adapter.acquire_lease()
        with pytest.raises(GenerationError):
            adapter.generate(list(range(20)), 10, 0.7, 0.8, 0)

    def test_kv_boundary_tracking(self):
        """Test KV boundary tracking."""
        adapter = ServerEngineAdapter(
            pool=None,
            model_path="/nonexistent",
            tokenizer_path="/nonexistent",
            context_capacity=4096,
        )
        assert adapter.kv_boundary() == 0
        adapter.reset()
        assert adapter.kv_boundary() == 0


class TestEventLedgerReconstruction:
    """Test EventLedger message reconstruction."""

    def test_reconstruct_messages(self):
        """Test reconstructing messages from events."""
        ledger = EventLedger()
        rev = Revision(0)

        ledger.append(EventKind.USER_MESSAGE, {"text": "Hello"}, rev)
        ledger.append(
            EventKind.ASSISTANT_MESSAGE,
            {"text": "Hi", "tool_calls": [{"call_id": "c1", "name": "test"}]},
            Revision(1),
        )
        ledger.append(
            EventKind.TOOL_RESULT,
            {"results": [{"call_id": "c1", "output": "result"}]},
            Revision(2),
        )

        messages = ledger.reconstruct_messages()
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["tool_calls"] == [{"call_id": "c1", "name": "test"}]
        assert messages[2]["role"] == "tool"
        assert messages[2]["tool_call_id"] == "c1"

    def test_reconstruct_up_to_revision(self):
        """Test reconstructing messages up to a revision."""
        ledger = EventLedger()
        rev = Revision(0)

        ledger.append(EventKind.USER_MESSAGE, {"text": "Msg 1"}, rev)
        ledger.append(EventKind.ASSISTANT_MESSAGE, {"text": "Resp 1"}, Revision(1))
        ledger.append(EventKind.USER_MESSAGE, {"text": "Msg 2"}, Revision(2))

        messages = ledger.reconstruct_messages(up_to=Revision(1))
        assert len(messages) == 2

    def test_single_tool_result_shape(self):
        """Test single tool result payload shape."""
        ledger = EventLedger()
        ledger.append(
            EventKind.TOOL_RESULT,
            {"call_id": "c1", "output": "single result"},
            Revision(0),
        )

        messages = ledger.reconstruct_messages()
        assert len(messages) == 1
        assert messages[0]["content"] == "single result"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
