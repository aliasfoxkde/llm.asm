#!/usr/bin/env python3
"""Tests for the P7.17 WebOS provider contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from webos_provider_mock import (  # noqa: E402
    API_VERSION,
    ContractError,
    MockProvider,
    check_contract,
)


class MockProviderContractTest(unittest.TestCase):
    def setUp(self):
        self.provider = MockProvider()

    def test_contract_suite_passes(self):
        self.assertEqual(check_contract(self.provider), [])

    def test_capabilities_shape(self):
        caps = self.provider.capabilities()
        self.assertEqual(caps["api_version"], API_VERSION)
        self.assertTrue(caps["models"])
        self.assertTrue(caps["backends"])

    def test_inference_deterministic(self):
        request = {
            "api_version": API_VERSION,
            "model": "mock-model-1",
            "prompt": "Hello",
            "max_tokens": 16,
        }
        first = self.provider.inference(request)
        second = self.provider.inference(request)
        self.assertEqual(first, second)

    def test_inference_respects_max_tokens(self):
        resp = self.provider.inference(
            {
                "api_version": API_VERSION,
                "model": "mock-model-1",
                "prompt": "a very long prompt " * 20,
                "max_tokens": 3,
            }
        )
        self.assertLessEqual(resp["tokens"], 3)

    def test_missing_prompt_rejected(self):
        with self.assertRaises(ContractError) as ctx:
            self.provider.inference({"api_version": API_VERSION, "model": "mock-model-1"})
        self.assertEqual(ctx.exception.status, 400)

    def test_unknown_model_rejected(self):
        with self.assertRaises(ContractError) as ctx:
            self.provider.inference(
                {
                    "api_version": API_VERSION,
                    "model": "nope",
                    "prompt": "Hi",
                }
            )
        self.assertEqual(ctx.exception.status, 404)

    def test_wrong_api_version_rejected(self):
        with self.assertRaises(ContractError) as ctx:
            self.provider.inference(
                {
                    "api_version": "0.9.0",
                    "model": "mock-model-1",
                    "prompt": "Hi",
                }
            )
        self.assertEqual(ctx.exception.status, 400)

    def test_health_shape(self):
        health = self.provider.health()
        self.assertEqual(health["status"], "healthy")
        self.assertIsInstance(health["model_loaded"], bool)


class ContractSuiteDetectionTest(unittest.TestCase):
    """The suite must actually catch violations, not just pass the mock."""

    def test_suite_catches_missing_api_version(self):
        class Broken(MockProvider):
            def inference(self, request):
                resp = super().inference(request)
                del resp["api_version"]
                return resp

        failures = check_contract(Broken())
        self.assertTrue(failures)

    def test_suite_catches_bad_health_status(self):
        class Broken(MockProvider):
            def health(self):
                return {"status": "mostly-fine", "model_loaded": True}

        failures = check_contract(Broken())
        self.assertTrue(any("health" in f for f in failures))


if __name__ == "__main__":
    unittest.main()
