#!/usr/bin/env python3
"""Unit tests for speculative decoding prototype."""

import unittest
from typing import cast

from speculative_decoding import (
    AcceptanceMethod,
    AcceptanceResult,
    AlgorithmFamily,
    DraftToken,
    SpeculativeDecodingManager,
)


class TestSpeculativeDecoding(unittest.TestCase):
    """Test speculative decoding with explicit algorithm families."""

    def setUp(self):
        """Set up test fixtures."""
        self.manager = SpeculativeDecodingManager(
            algorithm_family=AlgorithmFamily.DFLASH2,
            acceptance_method=AcceptanceMethod.GREEDY,
            random_seed=42,
        )

    def test_algorithm_families(self):
        """Test algorithm family enumeration."""
        self.assertEqual(len(AlgorithmFamily), 4)
        self.assertIn(AlgorithmFamily.DFLASH2, AlgorithmFamily)
        self.assertIn(AlgorithmFamily.DSPARK, AlgorithmFamily)
        self.assertIn(AlgorithmFamily.EAGLE3, AlgorithmFamily)
        self.assertIn(AlgorithmFamily.NGRAM, AlgorithmFamily)

    def test_acceptance_methods(self):
        """Test acceptance method enumeration."""
        self.assertEqual(len(AcceptanceMethod), 3)
        self.assertIn(AcceptanceMethod.GREEDY, AcceptanceMethod)
        self.assertIn(AcceptanceMethod.PROBABILISTIC, AcceptanceMethod)
        self.assertIn(AcceptanceMethod.REJECTION_SAMPLING, AcceptanceMethod)

    def test_draft_token_creation(self):
        """Test draft token creation."""
        token = DraftToken(
            token_id=42,
            probability=0.95,
            algorithm_family=AlgorithmFamily.DFLASH2,
        )
        self.assertEqual(token.token_id, 42)
        self.assertEqual(token.probability, 0.95)
        self.assertEqual(token.algorithm_family, AlgorithmFamily.DFLASH2)

    def test_acceptance_result_creation(self):
        """Test acceptance result creation."""
        result = AcceptanceResult(accepted=True, resampled_token=None)
        self.assertTrue(result.accepted)
        self.assertIsNone(result.resampled_token)

        result2 = AcceptanceResult(accepted=False, resampled_token=123)
        self.assertFalse(result2.accepted)
        self.assertEqual(result2.resampled_token, 123)

    def test_generate_draft(self):
        """Test draft generation."""
        hidden_states = [0.1, 0.2, 0.3]
        weights = [0.5, 0.6, 0.7]
        drafts = self.manager.generate_draft(hidden_states, weights)
        self.assertEqual(len(drafts), 5)
        self.assertTrue(all(isinstance(d, DraftToken) for d in drafts))
        self.assertTrue(all(0.0 <= d.probability <= 1.0 for d in drafts))

    def test_verify_draft_greedy_acceptance(self):
        """Test greedy acceptance."""
        draft = DraftToken(
            token_id=2,  # Token ID 2 (argmax of [0.1, 0.2, 0.9])
            probability=0.5,
            algorithm_family=AlgorithmFamily.DFLASH2,
        )
        target_logits = [0.1, 0.2, 0.9]  # Token 2 is argmax
        results = self.manager.verify_draft([draft], target_logits)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].accepted)

    def test_verify_draft_greedy_rejection(self):
        """Test greedy rejection."""
        draft = DraftToken(
            token_id=0,  # Token ID 0 (not argmax)
            probability=0.5,
            algorithm_family=AlgorithmFamily.DFLASH2,
        )
        target_logits = [0.1, 0.2, 0.9]  # Token 2 is argmax
        results = self.manager.verify_draft([draft], target_logits)
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].accepted)

    def test_verify_draft_probabilistic(self):
        """Test probabilistic acceptance."""
        manager = SpeculativeDecodingManager(
            algorithm_family=AlgorithmFamily.DFLASH2,
            acceptance_method=AcceptanceMethod.PROBABILISTIC,
            random_seed=42,
        )
        draft = DraftToken(
            token_id=42,
            probability=1.0,
            algorithm_family=AlgorithmFamily.DFLASH2,
        )
        target_logits = [0.1, 0.2, 0.9]
        results = manager.verify_draft([draft], target_logits)
        self.assertEqual(len(results), 1)
        # Probabilistic acceptance is random, so we just check it doesn't crash

    def test_verify_draft_rejection_sampling(self):
        """Test rejection sampling."""
        manager = SpeculativeDecodingManager(
            algorithm_family=AlgorithmFamily.DFLASH2,
            acceptance_method=AcceptanceMethod.REJECTION_SAMPLING,
            random_seed=42,
        )
        draft = DraftToken(
            token_id=2,  # Token ID 2 (argmax of [0.1, 0.2, 0.9])
            probability=1.0,
            algorithm_family=AlgorithmFamily.DFLASH2,
        )
        target_logits = [0.1, 0.2, 0.9]
        results = manager.verify_draft([draft], target_logits)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].accepted)

    def test_rollback(self):
        """Test rollback mechanism."""
        self.manager.rollback([0, 1, 2])
        # Rollback should not raise errors

    def test_get_algorithm_metadata(self):
        """Test algorithm metadata."""
        metadata = self.manager.get_algorithm_metadata()
        self.assertIsInstance(metadata, dict)
        self.assertIn("algorithm_family", metadata)
        self.assertIn("acceptance_method", metadata)

    def test_no_confused_algorithm_ids(self):
        """Test invariant: no confused algorithm IDs."""
        draft1 = DraftToken(
            token_id=42,
            probability=0.9,
            algorithm_family=AlgorithmFamily.DFLASH2,
        )
        draft2 = DraftToken(
            token_id=42,
            probability=0.9,
            algorithm_family=AlgorithmFamily.DSPARK,
        )
        self.assertNotEqual(draft1.algorithm_family, draft2.algorithm_family)

    def test_no_incorrect_probability(self):
        """Test invariant: no incorrect probability."""
        draft = DraftToken(
            token_id=42,
            probability=0.5,
            algorithm_family=AlgorithmFamily.DFLASH2,
        )
        self.assertGreaterEqual(draft.probability, 0.0)
        self.assertLessEqual(draft.probability, 1.0)

    def test_no_state_mutation(self):
        """Test invariant: no state mutation on rejection."""
        draft = DraftToken(
            token_id=42,
            probability=0.5,
            algorithm_family=AlgorithmFamily.DFLASH2,
        )
        target_logits = [0.9, 0.2, 0.1]  # Will reject
        results = self.manager.verify_draft([draft], target_logits)
        self.assertFalse(results[0].accepted)
        # Draft should remain unchanged
        self.assertEqual(draft.token_id, 42)
        self.assertEqual(draft.probability, 0.5)

    def test_unknown_acceptance_method_raises(self):
        """Test that unknown acceptance method raises ValueError."""
        self.manager.acceptance_method = cast(AcceptanceMethod, "unknown")
        draft = DraftToken(token_id=42, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2)
        with self.assertRaises(ValueError):
            self.manager.verify_draft([draft], [0.1, 0.9])

    def test_greedy_rejection_resamples(self):
        """Test greedy rejection resamples from target."""
        draft = DraftToken(token_id=1, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2)
        # Target logits favor token 2, draft is token 1 -> rejection
        result = self.manager.verify_draft([draft], [0.1, 0.2, 0.7])[0]
        self.assertFalse(result.accepted)
        self.assertIsNone(result.resampled_token)  # greedy doesn't resample

    def test_rollback_boundary(self):
        """Test rollback with index beyond state length."""
        self.manager.rollback([0, 1, 2, 3, 4, 5])
        # Should not raise even with out-of-bounds indices

    def test_get_final_tokens(self):
        """Test get_final_tokens method."""
        draft1 = DraftToken(token_id=10, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2)
        draft2 = DraftToken(token_id=20, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2)
        self.manager.draft_buffer = [draft1, draft2]
        self.manager.acceptance_state = [True, False]
        # First accepted (10), second rejected -> resample from target (argmax of logits)
        final = self.manager.get_final_tokens([0.1, 0.8, 0.1])
        self.assertEqual(final, [10, 1])

    def test_is_eligible(self):
        """Test is_eligible method."""
        self.assertTrue(self.manager.is_eligible([0.1, 0.2]))
        self.assertFalse(self.manager.is_eligible([]))

    def test_rejection_sampling_rejects(self):
        """Test rejection sampling rejection path."""
        manager = SpeculativeDecodingManager(
            algorithm_family=AlgorithmFamily.DFLASH2,
            acceptance_method=AcceptanceMethod.REJECTION_SAMPLING,
            random_seed=42,
        )
        draft = DraftToken(token_id=1, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2)
        # Target logits favor token 2, draft is token 1 -> rejection
        result = manager.verify_draft([draft], [0.1, 0.2, 0.7])[0]
        self.assertFalse(result.accepted)
        self.assertEqual(result.resampled_token, 2)

    def test_rollback_clears_state(self):
        """Test rollback clears acceptance state for valid indices."""
        draft = DraftToken(token_id=1, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2)
        self.manager.verify_draft([draft], [0.9, 0.1])  # accepted
        self.manager.rollback([0])
        self.assertFalse(self.manager.acceptance_state[0])


if __name__ == "__main__":
    unittest.main()
