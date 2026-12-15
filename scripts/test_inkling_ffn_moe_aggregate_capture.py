#!/usr/bin/env python3
"""Tests for ordered MoE aggregation and its convolution bridge."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
from verify_inkling_ffn_moe_aggregate_capture import (
    EMBEDDING,
    TOP_K,
    WEIGHT_SCALE,
    aggregate_ordered_experts,
    validate_post_conv_output,
    validate_product,
)


class MoeWeightedCaptureTest(unittest.TestCase):
    applied_weights: Any
    expected: Any
    expert_outputs: Any
    normalized_weights: Any

    def setUp(self) -> None:
        self.expert_outputs = np.linspace(-1, 1, 8 * TOP_K * EMBEDDING, dtype=np.float32)
        self.normalized_weights = np.linspace(0.01, 0.8, 8 * TOP_K, dtype=np.float32)
        self.applied_weights = self.normalized_weights * np.float32(WEIGHT_SCALE)
        self.expected = (
            self.expert_outputs.reshape(8, TOP_K, EMBEDDING)
            * self.applied_weights.reshape(8, TOP_K, 1)
        ).astype(np.float32)

    def test_accepts_exact_scale_and_broadcast_product(self) -> None:
        result = validate_product(
            self.expert_outputs, self.normalized_weights, self.applied_weights, self.expected
        )
        self.assertEqual(result["weighted_values"], 8 * TOP_K * EMBEDDING)
        self.assertTrue(result["applied_weights_bitwise_match_scale"])
        self.assertTrue(result["weighted_output_bitwise_match_f32_mul"])

    def test_rejects_wrong_scale_and_wrong_product(self) -> None:
        wrong_weights = self.applied_weights.copy()
        wrong_weights[0] += 0.01
        with self.assertRaisesRegex(AssertionError, "pinned scale"):
            validate_product(
                self.expert_outputs, self.normalized_weights, wrong_weights, self.expected
            )
        wrong_output = self.expected.copy()
        wrong_output[0, 0, 0] += 0.01
        with self.assertRaisesRegex(AssertionError, "weighted expert output"):
            validate_product(
                self.expert_outputs, self.normalized_weights, self.applied_weights, wrong_output
            )

    def test_rejects_nonfinite_inputs(self) -> None:
        bad_outputs = self.expert_outputs.copy()
        bad_outputs[0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_product(
                bad_outputs, self.normalized_weights, self.applied_weights, self.expected
            )

    def test_accepts_finite_post_conv_output(self) -> None:
        result = validate_post_conv_output(np.zeros(8 * EMBEDDING, dtype=np.float32))
        self.assertEqual(result["ffn_post_conv_values"], 8 * EMBEDDING)
        self.assertEqual(result["ffn_post_conv_max_abs"], 0.0)

    def test_rejects_wrong_post_conv_size_and_nonfinite(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected"):
            validate_post_conv_output(np.zeros(3, dtype=np.float32))
        invalid = np.zeros(8 * EMBEDDING, dtype=np.float32)
        invalid[-1] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_post_conv_output(invalid)

    def test_accepts_source_ordered_expert_sum(self) -> None:
        experts = (
            np.arange(TOP_K * 8 * EMBEDDING, dtype=np.float32).reshape(8, TOP_K, EMBEDDING) / 1000
        )
        expected = experts[:, 0, :].copy()
        for expert in range(1, TOP_K):
            expected = np.add(expected, experts[:, expert, :], dtype=np.float32)
        result = aggregate_ordered_experts(experts.reshape(-1), expected)
        self.assertEqual(result["aggregated_values"], 8 * EMBEDDING)
        self.assertTrue(result["ordered_f32_reduction_bitwise_match"])

    def test_rejects_different_expert_sum_order_result(self) -> None:
        experts = np.ones((8, TOP_K, EMBEDDING), dtype=np.float32)
        wrong = np.full((8, EMBEDDING), TOP_K + 1, dtype=np.float32)
        with self.assertRaisesRegex(AssertionError, "ordered F32"):
            aggregate_ordered_experts(experts.reshape(-1), wrong)


if __name__ == "__main__":
    unittest.main()
