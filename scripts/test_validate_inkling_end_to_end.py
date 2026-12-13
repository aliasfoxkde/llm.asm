#!/usr/bin/env python3
"""Deterministic tests for end-to-end validation."""

from __future__ import annotations

import unittest

from validate_inkling_end_to_end import (
    BoundaryValidation,
    ValidationManifest,
    create_validation_manifest,
    validate_final_logits,
    validate_generated_tokens,
    validate_input_boundary,
    validate_intermediate_layer,
)


class EndToEndValidationTest(unittest.TestCase):
    def test_validate_input_boundary_match(self) -> None:
        expected = [1, 2, 3]
        actual = [1, 2, 3]
        result = validate_input_boundary(expected, actual)
        self.assertTrue(result.match)
        self.assertEqual(result.boundary, "input")

    def test_validate_input_boundary_mismatch(self) -> None:
        expected = [1, 2, 3]
        actual = [1, 2, 4]
        result = validate_input_boundary(expected, actual)
        self.assertFalse(result.match)

    def test_validate_intermediate_layer_match(self) -> None:
        expected = [1.0, 2.0, 3.0]
        actual = [1.0, 2.0, 3.0]
        result = validate_intermediate_layer(expected, actual)
        self.assertTrue(result.match)
        self.assertEqual(result.boundary, "intermediate-layer")

    def test_validate_intermediate_layer_within_tolerance(self) -> None:
        expected = [1.0, 2.0, 3.0]
        actual = [1.000001, 2.000001, 3.000001]
        result = validate_intermediate_layer(expected, actual, tolerance=1e-5)
        self.assertTrue(result.match)

    def test_validate_intermediate_layer_outside_tolerance(self) -> None:
        expected = [1.0, 2.0, 3.0]
        actual = [1.1, 2.1, 3.1]
        result = validate_intermediate_layer(expected, actual, tolerance=1e-5)
        self.assertFalse(result.match)

    def test_validate_intermediate_layer_length_mismatch(self) -> None:
        expected = [1.0, 2.0, 3.0]
        actual = [1.0, 2.0]
        result = validate_intermediate_layer(expected, actual)
        self.assertFalse(result.match)

    def test_validate_final_logits_match(self) -> None:
        expected = [0.1, 0.2, 0.7]
        actual = [0.1, 0.2, 0.7]
        result = validate_final_logits(expected, actual)
        self.assertTrue(result.match)
        self.assertEqual(result.boundary, "final-logit")

    def test_validate_final_logits_within_tolerance(self) -> None:
        expected = [0.1, 0.2, 0.7]
        actual = [0.10001, 0.20001, 0.70001]
        result = validate_final_logits(expected, actual, tolerance=1e-4)
        self.assertTrue(result.match)

    def test_validate_generated_tokens_match(self) -> None:
        expected = [100, 200, 300]
        actual = [100, 200, 300]
        result = validate_generated_tokens(expected, actual)
        self.assertTrue(result.match)
        self.assertEqual(result.boundary, "generated-token")

    def test_validate_generated_tokens_mismatch(self) -> None:
        expected = [100, 200, 300]
        actual = [100, 200, 400]
        result = validate_generated_tokens(expected, actual)
        self.assertFalse(result.match)

    def test_create_validation_manifest_all_passed(self) -> None:
        boundaries = [
            validate_input_boundary([1, 2, 3], [1, 2, 3]),
            validate_generated_tokens([100], [100]),
        ]
        manifest = create_validation_manifest("rev123", boundaries, repeatability=3)
        self.assertTrue(manifest.all_passed)
        self.assertEqual(manifest.model_revision, "rev123")
        self.assertEqual(manifest.repeatability, 3)
        self.assertEqual(len(manifest.boundaries), 2)

    def test_create_validation_manifest_with_failure(self) -> None:
        boundaries = [
            validate_input_boundary([1, 2, 3], [1, 2, 3]),
            validate_generated_tokens([100], [200]),
        ]
        manifest = create_validation_manifest("rev123", boundaries)
        self.assertFalse(manifest.all_passed)


if __name__ == "__main__":
    unittest.main()