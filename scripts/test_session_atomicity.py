#!/usr/bin/env python3
"""Regression tests for session atomicity and tool-batch lifecycle."""

import sys
import threading
import time
import unittest

sys.path.insert(0, "scripts")

from session import (
    EventKind,
    FakeEngineAdapter,
    GenerationResult,
    OperationStatus,
    Revision,
    SessionIdentity,
    SessionState,
    StaleRevisionError,
    ToolCall,
    ToolResult,
)
from session.coordinator import SessionCoordinator


def make_identity():
    return SessionIdentity(
        session_id="sess_atomic",
        schema_version="1",
        model_hash="m1",
        tokenizer_hash="t1",
        template_id="qwen3",
        system_instruction_hash="s1",
        tool_registry_hash="tr1",
        kv_format="kv1",
        context_capacity=4096,
    )


class BlockingEngine(FakeEngineAdapter):
    """Fake engine that blocks generation until released."""

    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def generate(
        self, prompt_ids, max_tokens, temperature, top_p, seed, stop=None, cancel_event=None
    ):
        self.started.set()
        self.release.wait(timeout=2.0)
        return super().generate(
            prompt_ids,
            max_tokens,
            temperature,
            top_p,
            seed,
            stop=stop,
            cancel_event=cancel_event,
        )


class TestAtomicGeneration(unittest.TestCase):
    def _coordinator(self, adapter=None):
        adapter = adapter or FakeEngineAdapter()
        return SessionCoordinator(make_identity(), adapter), adapter

    def test_failed_generation_does_not_publish_user_event(self):
        adapter = FakeEngineAdapter()
        adapter.set_next_error(RuntimeError("generation failed"))
        coord, _ = self._coordinator(adapter)
        coord.start()
        try:
            op = coord.submit_user_message("hello", Revision(0), "key1")
            deadline = time.time() + 2.0
            while (
                op.status not in (OperationStatus.FAILED, OperationStatus.COMPLETED)
                and time.time() < deadline
            ):
                time.sleep(0.01)
            self.assertEqual(op.status, OperationStatus.FAILED)
            self.assertEqual(coord.revision.number, 0)
            self.assertEqual(coord.events, [])
        finally:
            coord.stop()

    def test_queued_operation_is_rejected_after_revision_change(self):
        adapter = BlockingEngine()
        coord, _ = self._coordinator(adapter)
        coord.start()
        try:
            first = coord.submit_user_message("first", Revision(0), "key1")
            self.assertTrue(adapter.started.wait(timeout=2.0))
            second = coord.submit_user_message("second", Revision(0), "key2")
            adapter.release.set()
            deadline = time.time() + 2.0
            while first.status != OperationStatus.COMPLETED and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(first.status, OperationStatus.COMPLETED)
            self.assertEqual(coord.revision.number, 2)
            self.assertEqual(second.status, OperationStatus.FAILED)
            self.assertIn("stale", second.error.lower())
            self.assertEqual(len(coord.events), 2)
        finally:
            adapter.release.set()
            coord.stop()

    def test_session_enters_generating_and_returns_ready(self):
        adapter = BlockingEngine()
        coord, _ = self._coordinator(adapter)
        coord.start()
        try:
            coord.submit_user_message("hello", Revision(0), "key1")
            self.assertTrue(adapter.started.wait(timeout=2.0))
            self.assertEqual(coord.state, SessionState.GENERATING)
            adapter.release.set()
            deadline = time.time() + 2.0
            while coord.state != SessionState.READY and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(coord.state, SessionState.READY)
        finally:
            adapter.release.set()
            coord.stop()

    def test_tool_batch_is_not_consumed_when_commit_is_rejected(self):
        adapter = FakeEngineAdapter()
        adapter.set_next_result(
            GenerationResult(
                text="calling tools",
                finish_reason="tool_calls",
                n_tokens=3,
                n_cached=0,
                tool_calls=[ToolCall(call_id="c1", name="lookup", arguments={}, declared_order=0)],
            )
        )
        coord, _ = self._coordinator(adapter)
        coord.start()
        try:
            coord.submit_user_message("use tool", Revision(0), "key1")
            deadline = time.time() + 2.0
            while coord.state != SessionState.AWAITING_TOOLS and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(coord.state, SessionState.AWAITING_TOOLS)
            coord.add_tool_result(ToolResult(call_id="c1", output="done"))
            with self.assertRaises(StaleRevisionError):
                coord.commit_tool_batch(Revision(999), "tool-key")
            self.assertTrue(coord.has_pending_tool_batch)
            self.assertEqual(coord.get_pending_tool_calls(), [])
        finally:
            coord.stop()

    def test_completed_operation_lookup_by_id(self):
        coord, _ = self._coordinator()
        coord.start()
        try:
            op = coord.submit_user_message("hello", Revision(0), "key1")
            deadline = time.time() + 2.0
            while op.status != OperationStatus.COMPLETED and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(op.status, OperationStatus.COMPLETED)
            found = coord.get_operation(op.operation_id)
            self.assertIsNotNone(found)
            self.assertEqual(found.operation_id, op.operation_id)
            self.assertEqual(found.kind, EventKind.USER_MESSAGE)
            self.assertEqual(found.payload, {"text": "hello"})
        finally:
            coord.stop()

    def test_cancel_in_flight_operation(self):
        """Cancelling a generating operation returns the session to READY."""
        adapter = BlockingEngine()
        coord, _ = self._coordinator(adapter)
        coord.start()
        try:
            op = coord.submit_user_message("hello", Revision(0), "key1")
            self.assertTrue(adapter.started.wait(timeout=2.0))
            self.assertEqual(coord.state, SessionState.GENERATING)
            # Cancel while generation is blocked
            self.assertTrue(coord.cancel_operation(op.operation_id))
            adapter.release.set()
            deadline = time.time() + 2.0
            while coord.state != SessionState.READY and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(coord.state, SessionState.READY)
        finally:
            adapter.release.set()
            coord.stop()

    def test_submit_tool_results_without_pending_batch_raises(self):
        """Submitting tool results when no batch is active raises InvalidStateError."""
        from session import InvalidStateError, ToolResult

        coord, _ = self._coordinator()
        coord.start()
        try:
            with self.assertRaises(InvalidStateError):
                coord.submit_tool_results(
                    [ToolResult(call_id="c1", output="done")], Revision(0), "key1"
                )
        finally:
            coord.stop()


if __name__ == "__main__":
    unittest.main()
