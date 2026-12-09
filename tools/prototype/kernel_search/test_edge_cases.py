#!/usr/bin/env python3
"""Edge case tests for kernel search."""

import unittest
from kernel_search import KernelSearchManager


class TestKernelSearchEdgeCases(unittest.TestCase):
    """Test edge cases for kernel search."""

    def test_zero_max_candidates(self):
        """Test with zero max_candidates."""
        manager = KernelSearchManager(max_candidates=0, beam_width=10)
        candidates = manager.generate_candidates({"dtype": "float32"})
        self.assertEqual(len(candidates), 0)

    def test_single_candidate(self):
        """Test with single candidate."""
        manager = KernelSearchManager(max_candidates=1, beam_width=10)
        candidates = manager.generate_candidates({"dtype": "float32"})
        self.assertLessEqual(len(candidates), 1)

    def test_large_beam_width(self):
        """Test with large beam width."""
        manager = KernelSearchManager(max_candidates=100, beam_width=1000)
        candidates = manager.generate_candidates({"dtype": "float32"})
        self.assertLessEqual(len(candidates), manager.max_candidates)

    def test_empty_operator_spec(self):
        """Test with empty operator spec."""
        manager = KernelSearchManager(max_candidates=100, beam_width=10)
        candidates = manager.generate_candidates({})
        self.assertGreater(len(candidates), 0)

    def test_missing_hardware_model_keys(self):
        """Test with missing hardware model keys."""
        manager = KernelSearchManager(max_candidates=100, beam_width=10)
        candidates = manager.generate_candidates({"dtype": "float32"})
        
        # Should use defaults
        estimates = manager.estimate_costs(candidates, {})
        self.assertEqual(len(estimates), len(candidates))


if __name__ == "__main__":
    unittest.main()