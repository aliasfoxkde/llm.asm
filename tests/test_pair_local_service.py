#!/usr/bin/env python3
"""Tests for the P7.15 local-service pairing prototype."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from pair_local_service import PairingService  # noqa: E402


class PairingCodeTest(unittest.TestCase):
    def setUp(self):
        self.service = PairingService()

    def test_code_length_and_alphabet(self):
        code = self.service.generate_pairing_code(length=6)
        self.assertEqual(len(code), 6)
        # Ambiguous characters excluded.
        for ch in code:
            self.assertNotIn(ch, "OIL")

    def test_code_is_one_time_use(self):
        code = self.service.generate_pairing_code()
        self.assertTrue(self.service.validate_pairing_code(code))
        self.assertFalse(self.service.validate_pairing_code(code))

    def test_unknown_code_rejected(self):
        self.assertFalse(self.service.validate_pairing_code("XXXXXX"))

    def test_expired_code_rejected(self):
        self.service.code_ttl_seconds = -1.0  # already expired
        code = self.service.generate_pairing_code()
        self.assertFalse(self.service.validate_pairing_code(code))

    def test_invalid_length_rejected(self):
        with self.assertRaises(ValueError):
            self.service.generate_pairing_code(length=2)


class TokenTest(unittest.TestCase):
    def setUp(self):
        self.service = PairingService()

    def test_token_validation(self):
        token = self.service.issue_token()
        self.assertTrue(self.service.validate_token(token))

    def test_unknown_token_rejected(self):
        self.assertFalse(self.service.validate_token("bogus"))

    def test_revoked_token_rejected(self):
        token = self.service.issue_token()
        self.assertTrue(self.service.revoke_token(token))
        self.assertFalse(self.service.validate_token(token))

    def test_revoking_unknown_token_returns_false(self):
        self.assertFalse(self.service.revoke_token("bogus"))

    def test_expired_token_rejected(self):
        self.service.token_ttl_seconds = -1.0
        token = self.service.issue_token()
        self.assertFalse(self.service.validate_token(token))


class PairingFlowTest(unittest.TestCase):
    def setUp(self):
        self.service = PairingService()

    def test_full_pairing_flow(self):
        code = self.service.generate_pairing_code()
        token = self.service.pair(code)
        self.assertIsNotNone(token)
        assert token is not None
        self.assertTrue(self.service.validate_token(token))

    def test_pair_with_bad_code_returns_none(self):
        self.assertIsNone(self.service.pair("WRONG1"))

    def test_pair_code_cannot_be_reused(self):
        code = self.service.generate_pairing_code()
        first = self.service.pair(code)
        second = self.service.pair(code)
        self.assertIsNotNone(first)
        self.assertIsNone(second)

    def test_discovery_requires_valid_token(self):
        self.assertIsNone(self.service.discover_capabilities("bogus"))
        token = self.service.issue_token()
        caps = self.service.discover_capabilities(token)
        self.assertIsNotNone(caps)
        assert caps is not None
        self.assertIn("api_version", caps)
        self.assertIn("models", caps)

    def test_discovery_denied_after_revocation(self):
        token = self.service.issue_token()
        self.service.revoke_token(token)
        self.assertIsNone(self.service.discover_capabilities(token))


if __name__ == "__main__":
    unittest.main()
