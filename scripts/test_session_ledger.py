#!/usr/bin/env python3
"""Tests for the prompt ledger and token segment tracking (SA3).

Run: python3 scripts/test_session_ledger.py -v
"""

import sys
import unittest

sys.path.insert(0, "scripts")

from session.prompt_ledger import (
    SegmentIdentity,
    TokenLedger,
    build_prompt_segments,
)


def simple_tokenize(text: str) -> list[int]:
    """Simple deterministic tokenizer for testing."""
    return [ord(c) % 1000 for c in text]


class TestSegmentIdentity(unittest.TestCase):
    def test_fingerprint_deterministic(self):
        id1 = SegmentIdentity(
            tokenizer_hash="tok1",
            template_id="qwen3",
            system_instruction_hash="sys1",
            tool_registry_hash="tool1",
        )
        id2 = SegmentIdentity(
            tokenizer_hash="tok1",
            template_id="qwen3",
            system_instruction_hash="sys1",
            tool_registry_hash="tool1",
        )
        self.assertEqual(id1.fingerprint(), id2.fingerprint())

    def test_fingerprint_changes_on_mismatch(self):
        id1 = SegmentIdentity(
            tokenizer_hash="tok1",
            template_id="qwen3",
            system_instruction_hash="sys1",
            tool_registry_hash="tool1",
        )
        id2 = SegmentIdentity(
            tokenizer_hash="tok2",
            template_id="qwen3",
            system_instruction_hash="sys1",
            tool_registry_hash="tool1",
        )
        self.assertNotEqual(id1.fingerprint(), id2.fingerprint())


class TestTokenLedger(unittest.TestCase):
    def _make_ledger(self):
        identity = SegmentIdentity(
            tokenizer_hash="tok1",
            template_id="qwen3",
            system_instruction_hash="sys1",
            tool_registry_hash="tool1",
        )
        return TokenLedger(identity, simple_tokenize)

    def test_append_segment(self):
        ledger = self._make_ledger()
        seg = ledger.append_segment("user", "Hello")
        self.assertEqual(seg.kind, "user")
        self.assertGreater(seg.token_count, 0)
        self.assertEqual(ledger.total_tokens, seg.token_count)

    def test_multiple_segments(self):
        ledger = self._make_ledger()
        ledger.append_segment("system", "You are helpful.")
        ledger.append_segment("user", "Hello")
        ledger.append_segment("assistant", "Hi there!")
        self.assertEqual(len(ledger.segments), 3)
        self.assertGreater(ledger.total_tokens, 0)

    def test_get_all_token_ids(self):
        ledger = self._make_ledger()
        ledger.append_segment("user", "AB")
        ledger.append_segment("assistant", "CD")
        ids = ledger.get_all_token_ids()
        self.assertEqual(len(ids), 4)

    def test_invalidate_from(self):
        ledger = self._make_ledger()
        ledger.append_segment("system", "System")
        ledger.append_segment("user", "User1")
        ledger.append_segment("user", "User2")
        initial_count = ledger.total_tokens
        ledger.invalidate_from(1)
        self.assertEqual(len(ledger.segments), 1)
        self.assertLess(ledger.total_tokens, initial_count)

    def test_full_rebuild(self):
        ledger = self._make_ledger()
        segments = [("system", "Sys"), ("user", "Usr")]
        ledger.full_rebuild(segments)
        self.assertEqual(len(ledger.segments), 2)

    def test_kv_boundary(self):
        ledger = self._make_ledger()
        ledger.append_segment("user", "Hello")
        ledger.kv_boundary = 5
        self.assertEqual(ledger.kv_boundary, 5)
        with self.assertRaises(ValueError):
            ledger.kv_boundary = 3  # Cannot decrease

    def test_verify_identity(self):
        ledger = self._make_ledger()
        same_id = SegmentIdentity(
            tokenizer_hash="tok1",
            template_id="qwen3",
            system_instruction_hash="sys1",
            tool_registry_hash="tool1",
        )
        diff_id = SegmentIdentity(
            tokenizer_hash="tok2",
            template_id="qwen3",
            system_instruction_hash="sys1",
            tool_registry_hash="tool1",
        )
        self.assertTrue(ledger.verify_identity(same_id))
        self.assertFalse(ledger.verify_identity(diff_id))

    def test_export_import_state(self):
        ledger = self._make_ledger()
        ledger.append_segment("user", "Hello")
        state = ledger.export_state()
        self.assertIn("identity_fingerprint", state)
        self.assertIn("total_tokens", state)

        ledger2 = self._make_ledger()
        ledger2.import_state(state)
        self.assertEqual(ledger2.total_tokens, ledger.total_tokens)

    def test_identity_properties(self):
        ledger = self._make_ledger()
        self.assertEqual(ledger.identity.tokenizer_hash, "tok1")
        self.assertEqual(len(ledger.identity_fingerprint), 16)


class TestBuildPromptSegments(unittest.TestCase):
    def test_basic_messages(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        segments = build_prompt_segments(messages)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][0], "user")
        self.assertEqual(segments[1][0], "assistant")

    def test_with_system_instruction(self):
        messages = [{"role": "user", "content": "Hello"}]
        segments = build_prompt_segments(messages, system_instruction="Be helpful")
        self.assertEqual(segments[0][0], "system")

    def test_with_tools(self):
        messages = [{"role": "user", "content": "Hello"}]
        tools = [{"type": "function", "function": {"name": "test"}}]
        segments = build_prompt_segments(messages, tools=tools)
        # Should have system (tools) + user
        self.assertGreaterEqual(len(segments), 2)

    def test_with_tool_calls(self):
        messages = [
            {"role": "user", "content": "What time is it?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "get_time", "arguments": {}}],
            },
            {"role": "tool", "content": "12:00"},
        ]
        segments = build_prompt_segments(messages)
        kinds = [s[0] for s in segments]
        self.assertIn("tool", kinds)


class TestEventLedger(unittest.TestCase):
    """Tests for EventLedger (ledger.py)."""

    def _make_ledger(self):
        from session.ledger import EventLedger
        from session.types import EventKind, Revision

        return EventLedger(), EventKind, Revision

    def test_append_and_get(self):
        ledger, EventKind, Revision = self._make_ledger()
        event = ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": "Hello"},
            parent_revision=Revision(0),
        )
        self.assertEqual(len(ledger), 1)
        retrieved = ledger.get(event.event_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.content["text"], "Hello")

    def test_get_range(self):
        ledger, EventKind, Revision = self._make_ledger()
        for i in range(5):
            ledger.append(
                kind=EventKind.USER_MESSAGE,
                content={"text": f"msg{i}"},
                parent_revision=Revision(i),
            )
        events = ledger.get_range(1, 3)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].content["text"], "msg1")

    def test_up_to_revision(self):
        ledger, EventKind, Revision = self._make_ledger()
        for i in range(5):
            ledger.append(
                kind=EventKind.USER_MESSAGE,
                content={"text": f"msg{i}"},
                parent_revision=Revision(i),
            )
        events = ledger.up_to_revision(Revision(2))
        self.assertEqual(len(events), 3)  # revisions 0, 1, 2

    def test_last_event(self):
        ledger, EventKind, Revision = self._make_ledger()
        self.assertIsNone(ledger.last_event())
        ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": "first"},
            parent_revision=Revision(0),
        )
        last = ledger.last_event()
        self.assertIsNotNone(last)
        self.assertEqual(last.content["text"], "first")

    def test_reconstruct_messages(self):
        ledger, EventKind, Revision = self._make_ledger()
        ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": "Hello"},
            parent_revision=Revision(0),
        )
        ledger.append(
            kind=EventKind.ASSISTANT_MESSAGE,
            content={"text": "Hi there"},
            parent_revision=Revision(1),
        )
        messages = ledger.reconstruct_messages()
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["role"], "assistant")

    def test_reconstruct_messages_with_tool_calls(self):
        ledger, EventKind, Revision = self._make_ledger()
        ledger.append(
            kind=EventKind.ASSISTANT_MESSAGE,
            content={
                "text": "Let me check",
                "tool_calls": [{"call_id": "c1", "name": "search", "arguments": {}}],
            },
            parent_revision=Revision(0),
        )
        messages = ledger.reconstruct_messages()
        self.assertEqual(len(messages), 1)
        self.assertIn("tool_calls", messages[0])

    def test_reconstruct_messages_with_tool_result(self):
        ledger, EventKind, Revision = self._make_ledger()
        ledger.append(
            kind=EventKind.TOOL_RESULT,
            content={"call_id": "c1", "output": "result data"},
            parent_revision=Revision(0),
        )
        messages = ledger.reconstruct_messages()
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "tool")
        self.assertEqual(messages[0]["tool_call_id"], "c1")

    def test_verify_integrity(self):
        ledger, EventKind, Revision = self._make_ledger()
        ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": "Hello"},
            parent_revision=Revision(0),
        )
        errors = ledger.verify_integrity()
        self.assertEqual(len(errors), 0)

    def test_all_events(self):
        ledger, EventKind, Revision = self._make_ledger()
        for i in range(3):
            ledger.append(
                kind=EventKind.USER_MESSAGE,
                content={"text": f"msg{i}"},
                parent_revision=Revision(i),
            )
        events = ledger.all_events()
        self.assertEqual(len(events), 3)

    def test_verify_integrity_detects_corruption(self):
        ledger, EventKind, Revision = self._make_ledger()
        event = ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": "Hello"},
            parent_revision=Revision(0),
        )
        # Tamper with the content hash
        object.__setattr__(event, "content_hash", "corrupted")
        errors = ledger.verify_integrity()
        self.assertTrue(any("content hash mismatch" in e for e in errors))

    def test_verify_integrity_detects_sequence_mismatch(self):
        """verify_integrity reports sequence mismatches."""
        ledger, EventKind, Revision = self._make_ledger()
        event = ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": "Hello"},
            parent_revision=Revision(0),
        )
        # Tamper with the sequence number
        object.__setattr__(event, "sequence", 99)
        errors = ledger.verify_integrity()
        self.assertTrue(any("sequence mismatch" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
