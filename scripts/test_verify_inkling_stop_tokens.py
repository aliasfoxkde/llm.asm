#!/usr/bin/env python3
"""Tests for strict, bounded Inkling GGUF token-metadata retrieval."""

import hashlib
import pathlib
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import verify_inkling_stop_tokens as verify


class Response:
    def __init__(self, status, content_range, content):
        self.status_code = status
        self.headers = {"Content-Range": content_range}
        self.content = content


class Session:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, headers, timeout):
        self.calls.append((url, headers, timeout))
        return self.response


class StopTokenFetchTest(unittest.TestCase):
    def test_accepts_only_exact_pinned_byte_range_and_digest(self):
        raw = b"head"
        digest = hashlib.sha256(raw).hexdigest()
        response = Response(206, "bytes 0-3/8", raw)
        session = Session(response)
        with patch.multiple(verify, HEADER_BYTES=4, FILE_BYTES=8, HEADER_SHA256=digest):
            self.assertEqual(verify.fetch_header("https://example.invalid/model", session), raw)
        self.assertEqual(session.calls[0][1]["Range"], "bytes=0-3")

    def test_rejects_status_range_length_and_hash_drift(self):
        raw = b"head"
        with patch.multiple(
            verify, HEADER_BYTES=4, FILE_BYTES=8, HEADER_SHA256=hashlib.sha256(raw).hexdigest()
        ):
            with self.assertRaisesRegex(ValueError, "HTTP 206"):
                verify.fetch_header("x", Session(Response(200, "bytes 0-3/8", raw)))
            with self.assertRaisesRegex(ValueError, "Content-Range"):
                verify.fetch_header("x", Session(Response(206, "bytes 0-3/9", raw)))
            with self.assertRaisesRegex(ValueError, "byte count"):
                verify.fetch_header("x", Session(Response(206, "bytes 0-3/8", b"bad")))
            with patch.object(verify, "HEADER_SHA256", "0" * 64):
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    verify.fetch_header("x", Session(Response(206, "bytes 0-3/8", raw)))

    def test_requires_a_unique_special_token_entry(self):
        tokenizer = {"added_tokens": [{"id": 200006, "content": "<|eos|>", "special": True}]}
        self.assertEqual(verify._special_id(tokenizer, "<|eos|>"), 200006)
        tokenizer["added_tokens"].append({"id": 200007, "content": "<|eos|>", "special": True})
        with self.assertRaisesRegex(ValueError, "exactly one"):
            verify._special_id(tokenizer, "<|eos|>")


if __name__ == "__main__":
    unittest.main()
