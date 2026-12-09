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
            tokenizer_hash="tok1", template_id="qwen3",
            system_instruction_hash="sys1", tool_registry_hash="tool1",
        )
        id2 = SegmentIdentity(
            tokenizer_hash="tok1", template_id="qwen3",
            system_instruction_hash="sys1", tool_registry_hash="tool1",
        )
        self.assertEqual(id1.fingerprint(), id2.fingerprint())

    def test_fingerprint_changes_on_mismatch(self):
        id1 = SegmentIdentity(
            tokenizer_hash="tok1", template_id="qwen3",
            system_instruction_hash="sys1", tool_registry_hash="tool1",
        )
        id2 = SegmentIdentity(
            tokenizer_hash="tok2", template_id="qwen3",
            system_instruction_hash="sys1", tool_registry_hash="tool1",
        )
        self.assertNotEqual(id1.fingerprint(), id2.fingerprint())


class TestTokenLedger(unittest.TestCase):
    def _make_ledger(self):
        identity = SegmentIdentity(
            tokenizer_hash="tok1", template_id="qwen3",
            system_instruction_hash="sys1", tool_registry_hash="tool1",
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
            tokenizer_hash="tok1", template_id="qwen3",
            system_instruction_hash="sys1", tool_registry_hash="tool1",
        )
        diff_id = SegmentIdentity(
            tokenizer_hash="tok2", template_id="qwen3",
            system_instruction_hash="sys1", tool_registry_hash="tool1",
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
            {"role": "assistant", "content": "", "tool_calls": [
                {"name": "get_time", "arguments": {}}
            ]},
            {"role": "tool", "content": "12:00"},
        ]
        segments = build_prompt_segments(messages)
        kinds = [s[0] for s in segments]
        self.assertIn("tool", kinds)


if __name__ == "__main__":
    unittest.main()
