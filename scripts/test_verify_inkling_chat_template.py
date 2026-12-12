#!/usr/bin/env python3
"""Offline tests for template rendering and tokenizer agreement."""

import hashlib
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from tokenizers import Tokenizer, models, pre_tokenizers
from verify_inkling_chat_template import render_template


def fixture():
    vocab = {"[UNK]": 0, "<|user|>": 1, "Hello": 2, "<|end|>": 3, "<|assistant|>": 4}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["<|user|>", "<|end|>", "<|assistant|>"])
    tokenizer_bytes = tokenizer.to_str().encode()
    template_bytes = (
        "{% for message in messages %}{{ '<|user|> ' + message['content'] + ' <|end|>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ ' <|assistant|>' }}{% endif %}"
    ).encode()
    manifest = {
        "base_model": {
            "revision": "a" * 40,
            "tokenizer": {
                "bytes": len(tokenizer_bytes),
                "sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
                "repository_revision": "a" * 40,
            },
            "chat_template": {
                "bytes": len(template_bytes),
                "sha256": hashlib.sha256(template_bytes).hexdigest(),
                "repository_revision": "a" * 40,
            },
            "config": {"vocab_size": 5},
        }
    }
    context = {
        "messages": [{"role": "user", "content": "Hello"}],
        "add_generation_prompt": True,
        "template_kwargs": {},
    }
    return tokenizer_bytes, template_bytes, manifest, context


class InklingChatTemplateTest(unittest.TestCase):
    def test_rendered_text_and_token_ids_match_direct_encoding(self):
        tok, template, manifest, context = fixture()
        result = render_template(tok, template, manifest, context)
        self.assertTrue(result["template_rendered"])
        self.assertFalse(result["model_inference_performed"])
        self.assertFalse(result["runtime_executable"])
        self.assertEqual(result["rendered_prompt"], "<|user|> Hello <|end|> <|assistant|>")
        self.assertEqual(result["token_ids"], [1, 2, 3, 4])
        self.assertTrue(result["generation_prompt_changes_render"])

    def test_rejects_asset_hash_drift(self):
        tok, template, manifest, context = fixture()
        manifest["base_model"]["chat_template"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "chat template hash"):
            render_template(tok, template, manifest, context)

    def test_requires_explicit_context_and_generation_setting(self):
        tok, template, manifest, context = fixture()
        context["add_generation_prompt"] = None
        with self.assertRaisesRegex(ValueError, "explicit boolean"):
            render_template(tok, template, manifest, context)


if __name__ == "__main__":
    unittest.main()
