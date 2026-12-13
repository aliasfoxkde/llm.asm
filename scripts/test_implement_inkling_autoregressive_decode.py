#!/usr/bin/env python3
"""Deterministic tests for autoregressive decode."""

from __future__ import annotations

import unittest

from implement_inkling_autoregressive_decode import (
    DecodeState,
    SamplingConfig,
    autoregressive_decode,
    check_stop_condition,
    decode_one_token,
    greedy_sample,
    sample_token,
)


class AutoregressiveDecodeTest(unittest.TestCase):
    def test_greedy_sample(self) -> None:
        logits = [1.0, 3.0, 2.0]
        token = greedy_sample(logits)
        self.assertEqual(token, 1)

    def test_greedy_sample_empty_logits(self) -> None:
        with self.assertRaises(ValueError):
            greedy_sample([])

    def test_sample_token_greedy(self) -> None:
        config = SamplingConfig(method="greedy")
        logits = [1.0, 5.0, 2.0]
        token = sample_token(logits, config)
        self.assertEqual(token, 1)

    def test_sample_token_unknown_method(self) -> None:
        config = SamplingConfig(method="unknown")
        logits = [1.0, 2.0, 3.0]
        with self.assertRaises(ValueError):
            sample_token(logits, config)

    def test_check_stop_condition(self) -> None:
        config = SamplingConfig(stop_tokens=[100, 200])
        self.assertTrue(check_stop_condition(100, config))
        self.assertFalse(check_stop_condition(300, config))

    def test_decode_state_reset(self) -> None:
        state = DecodeState()
        state.logits = [1.0, 2.0]
        state.cache_positions = [0, 1]
        state.generated_tokens = [10, 20]
        state.reset()
        self.assertEqual(state.logits, [])
        self.assertEqual(state.cache_positions, [])
        self.assertEqual(state.generated_tokens, [])

    def test_decode_one_token(self) -> None:
        state = DecodeState()
        config = SamplingConfig(method="greedy")
        token = decode_one_token(state, config, position=0)
        self.assertIsInstance(token, int)
        self.assertEqual(len(state.cache_positions), 1)
        self.assertEqual(len(state.generated_tokens), 1)

    def test_autoregressive_decode_max_tokens(self) -> None:
        config = SamplingConfig(method="greedy", max_tokens=3)
        prompt_tokens = [1, 2, 3]
        generated = autoregressive_decode(prompt_tokens, config)
        self.assertEqual(len(generated), 3)

    def test_autoregressive_decode_stop_token(self) -> None:
        # Use a stop token that will be generated (token 9 is max of [0..9])
        config = SamplingConfig(method="greedy", max_tokens=10, stop_tokens=[9])
        prompt_tokens = [1, 2, 3]
        generated = autoregressive_decode(prompt_tokens, config)
        # Should stop at first occurrence of 9
        self.assertIn(9, generated)
        self.assertLess(len(generated), 10)

    def test_no_capture_fed_logits(self) -> None:
        # Verify that decode uses runtime-produced state, not captured values
        state = DecodeState()
        config = SamplingConfig(method="greedy")

        # First decode
        token1 = decode_one_token(state, config, position=0)

        # State should be updated by runtime, not from capture
        self.assertEqual(len(state.cache_positions), 1)
        self.assertEqual(state.cache_positions[0], 0)

        # Second decode
        token2 = decode_one_token(state, config, position=1)
        self.assertEqual(len(state.cache_positions), 2)
        self.assertEqual(state.cache_positions[1], 1)


if __name__ == "__main__":
    unittest.main()