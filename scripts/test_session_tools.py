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
from session.types import InvalidStateError, ToolCall, ToolResult


class TestPendingToolCall(unittest.TestCase):
    def test_from_tool_call(self):
        tc = ToolCall(call_id="call_1", name="test", arguments={"x": 1}, declared_order=0)
        pc = PendingToolCall.from_tool_call(tc, 0)
        self.assertEqual(pc.call_id, "call_1")
        self.assertEqual(pc.name, "test")
        self.assertEqual(pc.declared_order, 0)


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


if __name__ == "__main__":
    unittest.main()
