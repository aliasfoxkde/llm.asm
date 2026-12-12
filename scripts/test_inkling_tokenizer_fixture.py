#!/usr/bin/env python3
"""Offline fail-closed tests for tokenizer/template fixture validation."""

from __future__ import annotations

import copy
import hashlib
import unittest

from tokenizers import Tokenizer, models, pre_tokenizers

from verify_inkling_tokenizer_fixture import validate_assets


def fixture_inputs():
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "What": 1, "is": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_bytes = tokenizer.to_str().encode()
    template_bytes = b"{% for message in messages %}{{ message['content'] }}{% endfor %}"
    manifest = {
        "base_model": {
            "revision": "a" * 40,
            "tokenizer": {
                "repository_revision": "a" * 40,
                "file": "tokenizer.json",
                "bytes": len(tokenizer_bytes),
                "sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
            },
            "chat_template": {
                "repository_revision": "a" * 40,
                "file": "chat_template.jinja",
                "bytes": len(template_bytes),
                "sha256": hashlib.sha256(template_bytes).hexdigest(),
            },
        }
    }
    fixture = {"input": {"prompt_utf8": "What is", "add_special": False, "token_ids": [1, 2]}}
    return tokenizer_bytes, template_bytes, manifest, fixture


class InklingTokenizerFixtureTests(unittest.TestCase):
    def test_token_ids_and_template_parse(self):
        result = validate_assets(*fixture_inputs())
        self.assertEqual(result["token_ids"], [1, 2])
        self.assertTrue(result["jinja_syntax_parses"])
        self.assertFalse(result["runtime_executable"])

    def test_rejects_tokenizer_byte_or_hash_drift(self):
        tokenizer, template, manifest, fixture = fixture_inputs()
        with self.assertRaisesRegex(ValueError, "byte count"):
            validate_assets(tokenizer + b"x", template, manifest, fixture)
        manifest = copy.deepcopy(manifest)
        manifest["base_model"]["tokenizer"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256"):
            validate_assets(tokenizer, template, manifest, fixture)

    def test_rejects_fixture_token_ids_and_template_syntax_drift(self):
        tokenizer, template, manifest, fixture = fixture_inputs()
        fixture = copy.deepcopy(fixture)
        fixture["input"]["token_ids"] = [2, 1]
        with self.assertRaisesRegex(ValueError, "tokenizer IDs"):
            validate_assets(tokenizer, template, manifest, fixture)
        invalid_template = b"{% for x in %}"
        manifest = copy.deepcopy(manifest)
        manifest["base_model"]["chat_template"]["bytes"] = len(invalid_template)
        manifest["base_model"]["chat_template"]["sha256"] = hashlib.sha256(
            invalid_template
        ).hexdigest()
        with self.assertRaisesRegex(ValueError, "does not parse as Jinja"):
            validate_assets(tokenizer, invalid_template, manifest, fixture_inputs()[3])

    def test_rejects_revision_mismatch(self):
        tokenizer, template, manifest, fixture = fixture_inputs()
        manifest["base_model"]["chat_template"]["repository_revision"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "revision"):
            validate_assets(tokenizer, template, manifest, fixture)


if __name__ == "__main__":
    unittest.main()
