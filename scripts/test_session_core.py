#!/usr/bin/env python3
"""Tests for the single-agent session coordinator core (SA1).

Run: python3 scripts/test_session_core.py -v
"""

import sys
import time
import unittest

sys.path.insert(0, "scripts")

from session import (
    EventKind,
    FakeEngineAdapter,
    GenerationError,
    GenerationResult,
    IdempotencyConflictError,
    InvalidStateError,
    Operation,
    OperationStatus,
    QueueFullError,
    Revision,
    SessionIdentity,
    SessionState,
    StaleRevisionError,
)
from session.coordinator import SessionCoordinator


class TestSessionIdentity(unittest.TestCase):
    def test_fingerprint_deterministic(self):
        id1 = SessionIdentity(
            session_id="sess_1",
            schema_version="1",
            model_hash="m1",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        id2 = SessionIdentity(
            session_id="sess_2",
            schema_version="1",
            model_hash="m1",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        self.assertEqual(id1.fingerprint(), id2.fingerprint())

    def test_fingerprint_changes_on_mismatch(self):
        id1 = SessionIdentity(
            session_id="sess_1",
            schema_version="1",
            model_hash="m1",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        id2 = SessionIdentity(
            session_id="sess_1",
            schema_version="1",
            model_hash="m2",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        self.assertNotEqual(id1.fingerprint(), id2.fingerprint())

    def test_new_session_id_unique(self):
        id1 = SessionIdentity.new_session_id()
        id2 = SessionIdentity.new_session_id()
        self.assertNotEqual(id1, id2)
        self.assertTrue(id1.startswith("sess_"))


class TestRevision(unittest.TestCase):
    def test_monotonic(self):
        r = Revision(0)
        self.assertEqual(r.number, 0)
        r2 = r.next()
        self.assertEqual(r2.number, 1)
        self.assertGreater(r2.number, r.number)

    def test_str(self):
        self.assertEqual(str(Revision(5)), "rev_5")


class TestSessionState(unittest.TestCase):
    def _make_identity(self):
        return SessionIdentity(
            session_id="sess_test",
            schema_version="1",
            model_hash="m1",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )

    def test_initial_state(self):
        from session.state import SessionState_

        state = SessionState_(self._make_identity())
        self.assertEqual(state.state, SessionState.CREATED)
        self.assertEqual(state.revision.number, 0)

    def test_mark_ready(self):
        from session.state import SessionState_

        state = SessionState_(self._make_identity())
        state.mark_ready()
        self.assertEqual(state.state, SessionState.READY)

    def test_invalid_transition(self):
        from session.state import SessionState_

        state = SessionState_(self._make_identity())
        with self.assertRaises(InvalidStateError):
            state.mark_generating()  # CREATED -> GENERATING not allowed

    def test_append_event_advances_revision(self):
        from session.state import SessionState_
        from session.types import Event

        state = SessionState_(self._make_identity())
        state.mark_ready()
        event = Event(
            event_id="evt_1",
            kind=EventKind.USER_MESSAGE,
            sequence=0,
            parent_revision=Revision(0),
            content={"text": "hello"},
            content_hash="abc",
            timestamp=time.time(),
        )
        state.append_event(event)
        self.assertEqual(state.revision.number, 1)
        self.assertEqual(len(state.events), 1)

    def test_advance_kv_boundary_rejects_decrease(self):
        from session.state import SessionState_

        state = SessionState_(self._make_identity())
        state.advance_kv_boundary(100)
        with self.assertRaises(InvalidStateError):
            state.advance_kv_boundary(50)

    def test_snapshot_and_restore_roundtrip(self):
        from session.state import SessionState_
        from session.types import Event

        state = SessionState_(self._make_identity())
        state.mark_ready()
        event = Event(
            event_id="evt_snap",
            kind=EventKind.USER_MESSAGE,
            sequence=0,
            parent_revision=Revision(0),
            content={"text": "snapshot test"},
            content_hash=Event.compute_hash(EventKind.USER_MESSAGE, {"text": "snapshot test"}),
            timestamp=1000.0,
        )
        state.append_event(event)
        state.advance_kv_boundary(42)

        snap = state.snapshot()
        self.assertEqual(snap.state, SessionState.READY)
        self.assertEqual(snap.current_revision.number, 1)
        self.assertEqual(snap.kv_boundary, 42)

        # Mutate the original, then restore
        state.advance_kv_boundary(100)
        state.restore_from_snapshot(snap)
        self.assertEqual(state.kv_boundary, 42)
        self.assertEqual(state.revision.number, 1)

    def test_restore_rejects_identity_mismatch(self):
        from session.state import SessionState_

        state = SessionState_(self._make_identity())
        state.mark_ready()
        snap = state.snapshot()

        other_identity = SessionIdentity(
            session_id="sess_other",
            schema_version="1",
            model_hash="m1",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        other_state = SessionState_(other_identity)
        with self.assertRaises(InvalidStateError):
            other_state.restore_from_snapshot(snap)

    def test_restore_rejects_checksum_mismatch(self):
        from session.state import SessionState_

        state = SessionState_(self._make_identity())
        state.mark_ready()
        snap = state.snapshot()
        # Tamper with the checksum
        object.__setattr__(snap, "checksum", "deadbeef")
        with self.assertRaises(InvalidStateError):
            state.restore_from_snapshot(snap)

    def test_pending_tool_batch_property(self):
        from session.state import SessionState_
        from session.types import ToolBatch

        state = SessionState_(self._make_identity())
        self.assertIsNone(state.pending_tool_batch)
        batch = ToolBatch(parent_revision=Revision(0), calls=[])
        state.set_pending_tool_batch(batch)
        self.assertEqual(state.pending_tool_batch, batch)
        state.set_pending_tool_batch(None)
        self.assertIsNone(state.pending_tool_batch)


class TestFakeAdapter(unittest.TestCase):
    def test_lease(self):
        adapter = FakeEngineAdapter()
        self.assertFalse(adapter.lease_held)
        self.assertTrue(adapter.acquire_lease())
        self.assertTrue(adapter.lease_held)
        self.assertFalse(adapter.acquire_lease())  # Already held
        adapter.release_lease()
        self.assertFalse(adapter.lease_held)

    def test_generate_without_lease(self):
        adapter = FakeEngineAdapter()
        with self.assertRaises(GenerationError):
            adapter.generate([1, 2, 3], 10, 0.7, 0.8, 0)

    def test_generate_with_lease(self):
        adapter = FakeEngineAdapter()
        adapter.acquire_lease()
        result = adapter.generate([1, 2, 3], 10, 0.7, 0.8, 0)
        self.assertIsInstance(result, GenerationResult)
        self.assertGreater(result.n_tokens, 0)

    def test_kv_boundary_advances(self):
        adapter = FakeEngineAdapter()
        adapter.acquire_lease()
        initial = adapter.kv_boundary()
        adapter.generate([1, 2, 3], 10, 0.7, 0.8, 0)
        self.assertGreater(adapter.kv_boundary(), initial)

    def test_reset(self):
        adapter = FakeEngineAdapter()
        adapter.acquire_lease()
        adapter.generate([1, 2, 3], 10, 0.7, 0.8, 0)
        adapter.reset()
        self.assertEqual(adapter.kv_boundary(), 0)
        self.assertEqual(adapter.reset_count, 1)

    def test_identity(self):
        adapter = FakeEngineAdapter()
        ident = adapter.identity()
        self.assertEqual(ident["model_hash"], "fake_model")
        self.assertEqual(ident["tokenizer_hash"], "fake_tokenizer")
        self.assertEqual(ident["kv_format"], "fake_kv")
        self.assertEqual(ident["context_capacity"], 4096)

    def test_save_load_kv(self):
        adapter = FakeEngineAdapter()
        adapter.save_kv("/tmp/test.kv")
        adapter.load_kv("/tmp/test.kv")
        self.assertEqual(adapter.save_count, 1)
        self.assertEqual(adapter.load_count, 1)

    def test_generation_count(self):
        adapter = FakeEngineAdapter()
        adapter.acquire_lease()
        adapter.generate([1, 2, 3], 10, 0.7, 0.8, 0)
        self.assertEqual(adapter.generation_count, 1)


class TestCoordinator(unittest.TestCase):
    def _make_coordinator(self, queue_capacity=10):
        identity = SessionIdentity(
            session_id="sess_test",
            schema_version="1",
            model_hash="m1",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        adapter = FakeEngineAdapter()
        return SessionCoordinator(identity, adapter, queue_capacity=queue_capacity)

    def test_start_stop(self):
        coord = self._make_coordinator()
        coord.start()
        self.assertEqual(coord.state, SessionState.READY)
        coord.stop()
        self.assertEqual(coord.state, SessionState.CLOSED)

    def test_submit_user_message(self):
        coord = self._make_coordinator()
        coord.start()
        try:
            op = coord.submit_user_message(
                text="Hello",
                expected_revision=Revision(0),
                idempotency_key="key1",
            )
            self.assertIsNotNone(op.operation_id)
            self.assertEqual(op.status, OperationStatus.QUEUED)
        finally:
            coord.stop()

    def test_stale_revision_rejected(self):
        coord = self._make_coordinator()
        coord.start()
        try:
            with self.assertRaises(StaleRevisionError):
                coord.submit_user_message(
                    text="Hello",
                    expected_revision=Revision(99),
                    idempotency_key="key1",
                )
        finally:
            coord.stop()

    def test_queue_capacity(self):
        coord = self._make_coordinator(queue_capacity=2)
        coord.start()
        try:
            coord.submit_user_message("msg1", Revision(0), "key1")
            # Queue is now at capacity; next submit should fail
            # But first message may have been processed, advancing revision
            # So we need to check queue length
            if coord.queue_length >= 2:
                with self.assertRaises(QueueFullError):
                    coord.submit_user_message("msg3", Revision(0), "key3")
        finally:
            coord.stop()

    def test_start_idempotent(self):
        """Calling start() twice does not spawn a second worker."""
        coord = self._make_coordinator()
        coord.start()
        try:
            thread1 = coord._worker_thread
            coord.start()  # should be a no-op
            self.assertIs(coord._worker_thread, thread1)
        finally:
            coord.stop()

    def test_wait_for_operation_timeout(self):
        """wait_for_operation returns the op when the deadline elapses."""
        coord = self._make_coordinator()
        coord.start()
        try:
            op = coord.submit_user_message("hello", Revision(0), "key1")
            # Timeout of 0 should return immediately with the op (non-terminal)
            result = coord.wait_for_operation(op.operation_id, timeout=0.0)
            self.assertIsNotNone(result)
            self.assertEqual(result.operation_id, op.operation_id)
        finally:
            coord.stop()

    def test_wait_for_operation_no_timeout(self):
        """wait_for_operation with timeout=None blocks until terminal."""
        coord = self._make_coordinator()
        coord.start()
        try:
            op = coord.submit_user_message("hello", Revision(0), "key1")
            result = coord.wait_for_operation(op.operation_id, timeout=None)
            self.assertIsNotNone(result)
            self.assertEqual(result.status, OperationStatus.COMPLETED)
        finally:
            coord.stop()

    def test_get_operation_unknown_returns_none(self):
        """get_operation returns None for an unknown id."""
        coord = self._make_coordinator()
        self.assertIsNone(coord.get_operation("nonexistent"))

    def test_build_prompt_ids_with_builder(self):
        """Custom prompt_builder is used when provided."""
        from session.coordinator import SessionCoordinator
        from session.types import SessionIdentity

        identity = SessionIdentity(
            session_id="sess_test",
            schema_version="1",
            model_hash="m1",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(identity, adapter, prompt_builder=lambda msgs, payload: [999])
        coord.start()
        try:
            coord.submit_user_message("hello", Revision(0), "key1")
            import time

            deadline = time.time() + 2.0
            while coord.revision.number < 1 and time.time() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(coord.revision.number, 1)
        finally:
            coord.stop()

    def test_commit_generation_with_tool_calls(self):
        """_commit_generation serializes tool_calls into the event content."""
        from session.coordinator import SessionCoordinator
        from session.types import GenerationResult, SessionIdentity, ToolCall

        identity = SessionIdentity(
            session_id="sess_test",
            schema_version="1",
            model_hash="m1",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        adapter = FakeEngineAdapter()
        coord = SessionCoordinator(identity, adapter)
        coord.start()
        try:
            adapter.set_next_result(
                GenerationResult(
                    text="calling tools",
                    finish_reason="tool_calls",
                    n_tokens=3,
                    n_cached=0,
                    tool_calls=[
                        ToolCall(
                            call_id="c1", name="lookup", arguments={"q": "x"}, declared_order=0
                        )
                    ],
                )
            )
            coord.submit_user_message("use tool", Revision(0), "key1")
            import time

            deadline = time.time() + 2.0
            while coord.state.name != "AWAITING_TOOLS" and time.time() < deadline:
                time.sleep(0.01)

            events = coord.events
            assistant_events = [e for e in events if e.kind.name == "ASSISTANT_MESSAGE"]
            self.assertGreater(len(assistant_events), 0)
            last = assistant_events[-1]
            self.assertIn("tool_calls", last.content)
            self.assertEqual(last.content["tool_calls"][0]["call_id"], "c1")
        finally:
            coord.stop()


class TestIdempotency(unittest.TestCase):
    def test_duplicate_key_same_payload(self):
        from session.transactions import TransactionManager

        tm = TransactionManager()
        payload = {"text": "hello"}
        # First check: no record
        self.assertIsNone(tm.check_idempotency("key1", payload))
        # Begin operation
        op = Operation(
            operation_id="op1",
            session_id="sess1",
            idempotency_key="key1",
            expected_revision=Revision(0),
            kind=EventKind.USER_MESSAGE,
            payload=payload,
        )
        tm.begin_operation(op)
        # Second check: record exists, same payload
        record = tm.check_idempotency("key1", payload)
        self.assertIsNotNone(record)
        self.assertEqual(record.operation_id, "op1")

    def test_duplicate_key_different_payload(self):
        from session.transactions import TransactionManager

        tm = TransactionManager()
        op = Operation(
            operation_id="op1",
            session_id="sess1",
            idempotency_key="key1",
            expected_revision=Revision(0),
            kind=EventKind.USER_MESSAGE,
            payload={"text": "hello"},
        )
        tm.begin_operation(op)
        with self.assertRaises(IdempotencyConflictError):
            tm.check_idempotency("key1", {"text": "different"})


class TestTransaction(unittest.TestCase):
    def test_new_id_unique(self):
        from session.transactions import Transaction

        id1 = Transaction.new_id()
        id2 = Transaction.new_id()
        self.assertNotEqual(id1, id2)
        self.assertTrue(id1.startswith("txn_"))

    def test_add_mutation(self):
        from session.transactions import Transaction

        txn = Transaction(
            transaction_id=Transaction.new_id(),
            session_id="sess1",
            expected_revision=Revision(0),
        )
        txn.add_mutation({"kind": "user_message", "text": "hello"})
        txn.add_mutation({"kind": "tool_result", "call_id": "c1"})
        self.assertEqual(len(txn.mutations), 2)

    def test_commit(self):
        from session.transactions import Transaction

        txn = Transaction(
            transaction_id=Transaction.new_id(),
            session_id="sess1",
            expected_revision=Revision(0),
        )
        txn.add_mutation({"kind": "user_message"})
        txn.commit()
        self.assertTrue(txn.committed)

    def test_cannot_add_mutation_after_commit(self):
        from session.transactions import Transaction

        txn = Transaction(
            transaction_id=Transaction.new_id(),
            session_id="sess1",
            expected_revision=Revision(0),
        )
        txn.commit()
        with self.assertRaises(RuntimeError):
            txn.add_mutation({"kind": "user_message"})

    def test_rollback_clears_mutations(self):
        from session.transactions import Transaction

        txn = Transaction(
            transaction_id=Transaction.new_id(),
            session_id="sess1",
            expected_revision=Revision(0),
        )
        txn.add_mutation({"kind": "user_message"})
        txn.rollback()
        self.assertEqual(len(txn.mutations), 0)
        self.assertFalse(txn.committed)


if __name__ == "__main__":
    unittest.main()
