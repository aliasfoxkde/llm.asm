#!/usr/bin/env python3
"""Edge case tests for speculative decoding."""

import unittest
from speculative_decoding import (
    SpeculativeDecodingManager,
    AlgorithmFamily,
    AcceptanceMethod,
    DraftToken,
)


class TestSpeculativeDecodingEdgeCases(unittest.TestCase):
    """Test edge cases for speculative decoding."""

    def test_empty_draft(self):
        """Test verification with empty draft."""
        manager = SpeculativeDecodingManager(
            algorithm_family=AlgorithmFamily.DFLASH2,
            acceptance_method=AcceptanceMethod.GREEDY,
            random_seed=42,
        )
        results = manager.verify_draft([], [0.1, 0.2, 0.9])
        self.assertEqual(len(results), 0)

    def test_empty_logits(self):
        """Test verification with empty logits."""
        manager = SpeculativeDecodingManager(
            algorithm_family=AlgorithmFamily.DFLASH2,
            acceptance_method=AcceptanceMethod.GREEDY,
            random_seed=42,
        )
        draft = DraftToken(token_id=0, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2)
        
        with self.assertRaises(ValueError):
            manager.verify_draft([draft], [])

    def test_single_token_logits(self):
        """Test verification with single token logits."""
        manager = SpeculativeDecodingManager(
            algorithm_family=AlgorithmFamily.DFLASH2,
            acceptance_method=AcceptanceMethod.GREEDY,
            random_seed=42,
        )
        draft = DraftToken(token_id=0, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2)
        results = manager.verify_draft([draft], [1.0])
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].accepted)

    def test_multiple_drafts(self):
        """Test verification with multiple drafts."""
        manager = SpeculativeDecodingManager(
            algorithm_family=AlgorithmFamily.DFLASH2,
            acceptance_method=AcceptanceMethod.GREEDY,
            random_seed=42,
        )
        drafts = [
            DraftToken(token_id=2, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2),
            DraftToken(token_id=0, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2),
            DraftToken(token_id=2, probability=0.5, algorithm_family=AlgorithmFamily.DFLASH2),
        ]
        logits = [0.1, 0.2, 0.9]
        results = manager.verify_draft(drafts, logits)
        
        self.assertEqual(len(results), 3)
        self.assertTrue(results[0].accepted)  # token_id=2 matches argmax
        self.assertFalse(results[1].accepted)  # token_id=0 doesn't match
        self.assertTrue(results[2].accepted)  # token_id=2 matches argmax

    def test_probability_bounds(self):
        """Test probability bounds."""
        draft = DraftToken(token_id=0, probability=0.0, algorithm_family=AlgorithmFamily.DFLASH2)
        self.assertGreaterEqual(draft.probability, 0.0)
        
        draft = DraftToken(token_id=0, probability=1.0, algorithm_family=AlgorithmFamily.DFLASH2)
        self.assertLessEqual(draft.probability, 1.0)


if __name__ == "__main__":
    unittest.main()