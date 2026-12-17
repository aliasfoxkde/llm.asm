#!/usr/bin/env python3
"""Tests for tool-batch transaction coordination (SA4).

Run: python3 scripts/test_session_tools.py -v
"""

import sys
import unittest

sys.path.insert(0, "scripts")

from session.tool_batch import (
    PendingToolCall,
    ToolBatchManager,
    ToolBatchTransaction,
)
from session.types import (
    InvalidStateError,
    Revision,
    ToolBatch,
    ToolCall,
    ToolResult,
)


class TestPendingToolCall(unittest.TestCase):
    def test_from_tool_call(self):
        tc = ToolCall(call_id="call_1", name="test", arguments={"x": 1}, declared_order=0)
        pc = PendingToolCall.from_tool_call(tc, 0)
        self.assertEqual(pc.call_id, "call_1")
        self.assertEqual(pc.name, "test")
        self.assertEqual(pc.declared_order, 0)

    def test_tool_call_new_id(self):
        id1 = ToolCall.new_id()
        id2 = ToolCall.new_id()
        self.assertNotEqual(id1, id2)
        self.assertTrue(id1.startswith("call_"))

    def test_tool_result_new_id(self):
        id1 = ToolResult.new_id()
        id2 = ToolResult.new_id()
        self.assertNotEqual(id1, id2)
        self.assertTrue(id1.startswith("res_"))


class TestToolBatchTransaction(unittest.TestCase):
    def _make_batch(self):
        calls = [
            ToolCall(call_id="call_1", name="tool_a", arguments={}, declared_order=0),
            ToolCall(call_id="call_2", name="tool_b", arguments={}, declared_order=0),
        ]
        pending = [PendingToolCall.from_tool_call(c, i) for i, c in enumerate(calls)]
        return ToolBatchTransaction(
            batch_id="batch_test",
            assistant_message_id="msg_1",
            pending_calls=pending,
        )

    def test_initial_state(self):
        batch = self._make_batch()
        self.assertFalse(batch.is_complete)
        self.assertEqual(len(batch.missing_calls), 2)

    def test_add_result(self):
        batch = self._make_batch()
        result = ToolResult(call_id="call_1", output="result1")
        batch.add_result(result)
        self.assertFalse(batch.is_complete)
        self.assertEqual(len(batch.missing_calls), 1)

    def test_complete_batch(self):
        batch = self._make_batch()
        batch.add_result(ToolResult(call_id="call_1", output="r1"))
        batch.add_result(ToolResult(call_id="call_2", output="r2"))
        self.assertTrue(batch.is_complete)
        self.assertEqual(len(batch.missing_calls), 0)

    def test_duplicate_result_rejected(self):
        batch = self._make_batch()
        batch.add_result(ToolResult(call_id="call_1", output="r1"))
        with self.assertRaises(InvalidStateError):
            batch.add_result(ToolResult(call_id="call_1", output="r2"))

    def test_unknown_call_id_rejected(self):
        batch = self._make_batch()
        with self.assertRaises(InvalidStateError):
            batch.add_result(ToolResult(call_id="unknown", output="r"))

    def test_ordered_results(self):
        batch = self._make_batch()
        # Add in reverse order
        batch.add_result(ToolResult(call_id="call_2", output="r2"))
        batch.add_result(ToolResult(call_id="call_1", output="r1"))
        results = batch.get_ordered_results()
        self.assertEqual(results[0].call_id, "call_1")
        self.assertEqual(results[1].call_id, "call_2")


class TestToolBatch(unittest.TestCase):
    """Tests for the ToolBatch dataclass in types.py."""

    def _make_batch(self):
        return ToolBatch(
            parent_revision=Revision(0),
            calls=[
                ToolCall(call_id="c1", name="tool_a", arguments={}, declared_order=0),
                ToolCall(call_id="c2", name="tool_b", arguments={}, declared_order=1),
            ],
        )

    def test_is_complete_false_initially(self):
        batch = self._make_batch()
        self.assertFalse(batch.is_complete())

    def test_is_complete_true_when_all_results_present(self):
        batch = self._make_batch()
        batch.results["c1"] = ToolResult(call_id="c1", output="r1")
        batch.results["c2"] = ToolResult(call_id="c2", output="r2")
        self.assertTrue(batch.is_complete())

    def test_validate_results_no_errors(self):
        batch = self._make_batch()
        batch.results["c1"] = ToolResult(call_id="c1", output="r1")
        batch.results["c2"] = ToolResult(call_id="c2", output="r2")
        self.assertEqual(batch.validate_results(), [])

    def test_validate_results_unknown_call_id(self):
        batch = self._make_batch()
        batch.results["unknown"] = ToolResult(call_id="unknown", output="r")
        errors = batch.validate_results()
        self.assertTrue(any("Unknown call IDs" in e for e in errors))

    def test_validate_results_missing_results(self):
        batch = self._make_batch()
        batch.results["c1"] = ToolResult(call_id="c1", output="r1")
        errors = batch.validate_results()
        self.assertTrue(any("Missing results" in e for e in errors))


class TestToolBatchManager(unittest.TestCase):
    def test_begin_batch(self):
        mgr = ToolBatchManager()
        calls = [ToolCall(call_id="c1", name="t", arguments={}, declared_order=0)]
        batch = mgr.begin_batch("msg_1", calls)
        self.assertIsNotNone(batch)
        self.assertTrue(mgr.has_active_batch)

    def test_cannot_begin_two_batches(self):
        mgr = ToolBatchManager()
        calls = [ToolCall(call_id="c1", name="t", arguments={}, declared_order=0)]
        mgr.begin_batch("msg_1", calls)
        with self.assertRaises(InvalidStateError):
            mgr.begin_batch("msg_2", calls)

    def test_add_result_to_batch(self):
        mgr = ToolBatchManager()
        calls = [ToolCall(call_id="c1", name="t", arguments={}, declared_order=0)]
        mgr.begin_batch("msg_1", calls)
        mgr.add_result(ToolResult(call_id="c1", output="done"))
        self.assertTrue(mgr.active_batch.is_complete)

    def test_commit_no_batch_raises(self):
        mgr = ToolBatchManager()
        with self.assertRaises(InvalidStateError):
            mgr.commit_batch()

    def test_commit_incomplete_batch_raises(self):
        mgr = ToolBatchManager()
        calls = [
            ToolCall(call_id="c1", name="t", arguments={}, declared_order=0),
            ToolCall(call_id="c2", name="t", arguments={}, declared_order=0),
        ]
        mgr.begin_batch("msg_1", calls)
        mgr.add_result(ToolResult(call_id="c1", output="done"))
        with self.assertRaises(InvalidStateError):
            mgr.commit_batch()

    def test_commit_complete_batch(self):
        mgr = ToolBatchManager()
        calls = [ToolCall(call_id="c1", name="t", arguments={}, declared_order=0)]
        mgr.begin_batch("msg_1", calls)
        mgr.add_result(ToolResult(call_id="c1", output="done"))
        results = mgr.commit_batch()
        self.assertEqual(len(results), 1)
        self.assertFalse(mgr.has_active_batch)

    def test_cancel_batch(self):
        mgr = ToolBatchManager()
        calls = [ToolCall(call_id="c1", name="t", arguments={}, declared_order=0)]
        mgr.begin_batch("msg_1", calls)
        mgr.cancel_batch()
        self.assertFalse(mgr.has_active_batch)

    def test_get_missing_calls(self):
        mgr = ToolBatchManager()
        calls = [
            ToolCall(call_id="c1", name="t", arguments={}, declared_order=0),
            ToolCall(call_id="c2", name="t", arguments={}, declared_order=0),
        ]
        mgr.begin_batch("msg_1", calls)
        mgr.add_result(ToolResult(call_id="c1", output="done"))
        missing = mgr.get_missing_calls()
        self.assertEqual(missing, ["c2"])

    def test_export_state(self):
        mgr = ToolBatchManager()
        calls = [ToolCall(call_id="c1", name="t", arguments={}, declared_order=0)]
        mgr.begin_batch("msg_1", calls)
        state = mgr.export_state()
        self.assertIn("active_batch", state)
        self.assertIsNotNone(state["active_batch"])

    def test_peek_batch(self):
        mgr = ToolBatchManager()
        self.assertIsNone(mgr.peek_batch())
        calls = [ToolCall(call_id="c1", name="t", arguments={}, declared_order=0)]
        batch = mgr.begin_batch("msg_1", calls)
        self.assertEqual(mgr.peek_batch(), batch)
        self.assertTrue(mgr.has_active_batch)  # peek does not consume

    def test_restore_batch(self):
        mgr = ToolBatchManager()
        calls = [ToolCall(call_id="c1", name="t", arguments={}, declared_order=0)]
        batch = mgr.begin_batch("msg_1", calls)
        mgr.cancel_batch()
        self.assertFalse(mgr.has_active_batch)
        mgr.restore_batch(batch)
        self.assertTrue(mgr.has_active_batch)


class TestCoordinatorToolBatchIntegration(unittest.TestCase):
    """Tests for coordinator tool batch integration paths."""

    def _make_coordinator(self):
        from session.adapter import FakeEngineAdapter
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
        return SessionCoordinator(identity, adapter)

    def test_has_pending_tool_batch_initially_false(self):
        coord = self._make_coordinator()
        self.assertFalse(coord.has_pending_tool_batch)

    def test_get_pending_tool_calls_empty(self):
        coord = self._make_coordinator()
        self.assertEqual(coord.get_pending_tool_calls(), [])

    def test_add_tool_result_no_batch_raises(self):
        coord = self._make_coordinator()
        with self.assertRaises(InvalidStateError):
            coord.add_tool_result(ToolResult(call_id="c1", output="done"))

    def test_commit_tool_batch_no_batch_raises(self):
        coord = self._make_coordinator()
        from session.types import Revision

        with self.assertRaises(InvalidStateError):
            coord.commit_tool_batch(Revision(0), "key1")

    def test_commit_tool_batch_stale_revision_raises(self):
        coord = self._make_coordinator()
        from session.types import Revision

        # Batch check happens before revision check
        with self.assertRaises(InvalidStateError):
            coord.commit_tool_batch(Revision(999), "key1")

    def test_submit_tool_results_unknown_call_id_raises(self):
        """Tool results referencing an unknown call_id are rejected."""
        coord = self._make_coordinator()
        from session.types import Revision

        coord.start()
        try:
            # Trigger tool calls so a batch becomes active
            from session.adapter import FakeEngineAdapter
            from session.types import GenerationResult, ToolCall

            adapter = coord._adapter
            assert isinstance(adapter, FakeEngineAdapter)
            adapter.set_next_result(
                GenerationResult(
                    text="calling tools",
                    finish_reason="tool_calls",
                    n_tokens=3,
                    n_cached=0,
                    tool_calls=[
                        ToolCall(call_id="c1", name="lookup", arguments={}, declared_order=0)
                    ],
                )
            )
            coord.submit_user_message("use tool", Revision(0), "key1")
            import time

            deadline = time.time() + 2.0
            while coord.state.name != "AWAITING_TOOLS" and time.time() < deadline:
                time.sleep(0.01)

            # Submit a result for an unknown call id
            with self.assertRaises(InvalidStateError):
                coord.submit_tool_results(
                    [ToolResult(call_id="unknown", output="done")],
                    Revision(coord.revision.number),
                    "key2",
                )
        finally:
            coord.stop()

    def test_idempotent_retry_returns_completed_operation(self):
        """Resubmitting a completed operation's key returns the original result."""
        coord = self._make_coordinator()
        from session.types import Revision

        coord.start()
        try:
            op1 = coord.submit_user_message("hello", Revision(0), "key1")
            result = coord.wait_for_operation(op1.operation_id, timeout=2.0)
            assert result is not None
            assert result.status.name == "COMPLETED"

            # Same key, same payload: returns the completed operation
            op2 = coord.submit_user_message("hello", Revision(0), "key1")
            self.assertEqual(op2.operation_id, op1.operation_id)
            self.assertEqual(op2.status.name, "COMPLETED")
        finally:
            coord.stop()

    def test_submit_user_message_with_generation_params(self):
        """Generation params are carried in the operation payload."""
        coord = self._make_coordinator()
        from session.types import Revision

        coord.start()
        try:
            op = coord.submit_user_message(
                "hello",
                Revision(0),
                "key1",
                generation={"max_tokens": 64, "temperature": 0.5},
            )
            self.assertEqual(op.payload["generation"]["max_tokens"], 64)
            self.assertEqual(op.payload["generation"]["temperature"], 0.5)
        finally:
            coord.stop()


if __name__ == "__main__":
    unittest.main()
