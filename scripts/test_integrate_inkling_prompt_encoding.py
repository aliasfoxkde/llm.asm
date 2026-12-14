#!/usr/bin/env python3
"""Deterministic tests for prompt encoding and conversation/template contract."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from integrate_inkling_prompt_encoding import (
    ChatTemplate,
    TokenizerFixture,
    apply_chat_template,
    check_stop_tokens,
    encode_prompt,
    load_chat_template,
    load_tokenizer_fixture,
)


class PromptEncodingTest(unittest.TestCase):
    def test_load_tokenizer_fixture(self) -> None:
        fixture_data = {
            "prompt_utf8": "What is 1 + 1?",
            "token_ids": [1775, 149884, 220, 16, 196986, 220, 16, 30],
            "stop_tokens": [30],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(fixture_data, f)
            f.flush()
            fixture = load_tokenizer_fixture(Path(f.name))

        self.assertEqual(fixture.prompt_utf8, "What is 1 + 1?")
        self.assertEqual(len(fixture.token_ids), 8)
        self.assertEqual(fixture.positions, list(range(8)))
        self.assertEqual(fixture.stop_tokens, [30])

    def test_load_chat_template(self) -> None:
        template_data = {
            "template": "{role}: {content}",
            "special_tokens": {"bos": 1, "eos": 2},
            "batch_semantics": "single",
            "stop_token_rules": ["stop_on_eos"],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(template_data, f)
            f.flush()
            template = load_chat_template(Path(f.name))

        self.assertEqual(template.template_str, "{role}: {content}")
        self.assertEqual(template.special_tokens["bos"], 1)
        self.assertEqual(template.batch_semantics, "single")

    def test_encode_prompt(self) -> None:
        fixture = TokenizerFixture(
            prompt_utf8="Test",
            token_ids=[1, 2, 3],
            positions=[0, 1, 2],
            stop_tokens=[],
        )
        encoded = encode_prompt(fixture)
        self.assertEqual(encoded["prompt"], "Test")
        self.assertEqual(encoded["token_ids"], [1, 2, 3])
        self.assertEqual(encoded["length"], 3)

    def test_apply_chat_template(self) -> None:
        template = ChatTemplate(
            template_str="{role}: {content}",
            special_tokens={},
            batch_semantics="single",
            stop_token_rules=[],
        )
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        rendered = apply_chat_template(template, messages)
        self.assertIn("user: Hello", rendered)
        self.assertIn("assistant: Hi", rendered)

    def test_check_stop_tokens_found(self) -> None:
        token_ids = [1, 2, 30, 4, 5]
        stop_tokens = [30]
        pos = check_stop_tokens(token_ids, stop_tokens)
        self.assertEqual(pos, 2)

    def test_check_stop_tokens_not_found(self) -> None:
        token_ids = [1, 2, 3, 4, 5]
        stop_tokens = [30]
        pos = check_stop_tokens(token_ids, stop_tokens)
        self.assertIsNone(pos)

    def test_empty_prompt(self) -> None:
        fixture = TokenizerFixture(
            prompt_utf8="",
            token_ids=[],
            positions=[],
            stop_tokens=[],
        )
        encoded = encode_prompt(fixture)
        self.assertEqual(encoded["length"], 0)

    def test_unicode_prompt(self) -> None:
        fixture = TokenizerFixture(
            prompt_utf8="Hello 世界",
            token_ids=[1, 2, 3, 4, 5],
            positions=[0, 1, 2, 3, 4],
            stop_tokens=[],
        )
        encoded = encode_prompt(fixture)
        self.assertEqual(encoded["prompt"], "Hello 世界")
        self.assertEqual(encoded["length"], 5)

    def test_multi_message_prompt(self) -> None:
        template = ChatTemplate(
            template_str="{role}: {content}",
            special_tokens={},
            batch_semantics="single",
            stop_token_rules=[],
        )
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
        rendered = apply_chat_template(template, messages)
        self.assertIn("system: You are helpful", rendered)
        self.assertIn("user: Question", rendered)
        self.assertIn("assistant: Answer", rendered)


if __name__ == "__main__":
    unittest.main()
