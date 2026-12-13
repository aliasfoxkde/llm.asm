#!/usr/bin/env python3
"""Deterministic tests for state, context and failure behavior validation."""

from __future__ import annotations

import unittest

from validate_inkling_state_context import (
    TestResult,
    run_regression_suite,
    test_allocation_failures,
    test_context_limits,
    test_empty_prompt,
    test_malformed_artifacts,
    test_multi_token_prompt,
    test_multi_turn,
    test_repeated_decode,
    test_request_cancellation,
    test_reset,
    test_stop_tokens,
)


class StateContextValidationTest(unittest.TestCase):
    def test_empty_prompt(self) -> None:
        result = test_empty_prompt({})
        self.assertTrue(result.passed)
        self.assertEqual(result.name, "empty_prompt")

    def test_multi_token_prompt(self) -> None:
        result = test_multi_token_prompt({})
        self.assertTrue(result.passed)
        self.assertEqual(result.name, "multi_token_prompt")

    def test_multi_turn(self) -> None:
        result = test_multi_turn({})
        self.assertTrue(result.passed)
        self.assertEqual(result.name, "multi_turn")

    def test_reset(self) -> None:
        state = {"counter": 5}
        result = test_reset(state)
        self.assertTrue(result.passed)
        self.assertEqual(state["counter"], 0)

    def test_context_limits(self) -> None:
        result = test_context_limits({})
        self.assertTrue(result.passed)
        self.assertEqual(result.name, "context_limits")

    def test_repeated_decode(self) -> None:
        result = test_repeated_decode({})
        self.assertTrue(result.passed)
        self.assertEqual(result.name, "repeated_decode")

    def test_stop_tokens(self) -> None:
        result = test_stop_tokens({})
        self.assertTrue(result.passed)
        self.assertEqual(result.name, "stop_tokens")

    def test_malformed_artifacts(self) -> None:
        result = test_malformed_artifacts({})
        self.assertTrue(result.passed)
        self.assertEqual(result.name, "malformed_artifacts")

    def test_allocation_failures(self) -> None:
        result = test_allocation_failures({})
        self.assertTrue(result.passed)
        self.assertEqual(result.name, "allocation_failures")

    def test_request_cancellation(self) -> None:
        state = {"data": "test"}
        result = test_request_cancellation(state)
        self.assertTrue(result.passed)
        self.assertEqual(len(state), 0)

    def test_run_regression_suite(self) -> None:
        suite = run_regression_suite()
        self.assertTrue(suite.all_passed)
        self.assertEqual(len(suite.results), 10)
        self.assertFalse(suite.state_leakage)
        self.assertFalse(suite.partial_writes)

    def test_regression_suite_no_failures(self) -> None:
        suite = run_regression_suite()
        for result in suite.results:
            self.assertTrue(result.passed, f"Test {result.name} failed: {result.error}")


if __name__ == "__main__":
    unittest.main()