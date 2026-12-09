#!/usr/bin/env python3
"""Unit tests for kernel search prototype."""

import unittest
from kernel_search import KernelSearchManager, CandidateSchedule


class TestKernelSearch(unittest.TestCase):
    """Test kernel search with BEAM."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.manager = KernelSearchManager(max_candidates=50, beam_width=5)
        self.operator_spec = {"dtype": "float32", "shape": (128, 128), "layout": "row_major"}
        self.hardware_resource_model = {"max_registers": 65536, "max_shared_memory": 49152}
    
    def test_generate_candidates(self):
        """Test candidate generation."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        self.assertGreater(len(candidates), 0)
        self.assertLessEqual(len(candidates), 50)
        self.assertTrue(all(isinstance(c, CandidateSchedule) for c in candidates))
    
    def test_estimate_costs(self):
        """Test cost estimation."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        estimates = self.manager.estimate_costs(candidates, self.hardware_resource_model)
        self.assertEqual(len(estimates), len(candidates))
        self.assertTrue(all(e.total_cost >= 0 for e in estimates))
    
    def test_validate(self):
        """Test validation against oracle."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        
        # Mock oracle that returns 0.0 (perfect match)
        def oracle(candidate):
            return 0.0
        
        results = self.manager.validate(candidates, oracle)
        self.assertEqual(len(results), len(candidates))
        self.assertTrue(all(r.passed for r in results))
    
    def test_validate_with_error(self):
        """Test validation with error."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        
        # Mock oracle that returns large error
        def oracle(candidate):
            return 1.0
        
        results = self.manager.validate(candidates, oracle)
        self.assertEqual(len(results), len(candidates))
        self.assertFalse(all(r.passed for r in results))
    
    def test_beam_search(self):
        """Test BEAM search."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        estimates = self.manager.estimate_costs(candidates, self.hardware_resource_model)
        
        # Mock oracle that returns 0.0 (perfect match)
        def oracle(candidate):
            return 0.0
        
        results = self.manager.validate(candidates, oracle)
        best = self.manager.beam_search(candidates, estimates, results)
        
        self.assertIsNotNone(best)
        self.assertIsInstance(best, CandidateSchedule)
    
    def test_beam_search_no_valid_candidates(self):
        """Test BEAM search with no valid candidates."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        estimates = self.manager.estimate_costs(candidates, self.hardware_resource_model)
        
        # Mock oracle that returns large error
        def oracle(candidate):
            return 1.0
        
        results = self.manager.validate(candidates, oracle)
        best = self.manager.beam_search(candidates, estimates, results)
        
        self.assertIsNone(best)
    
    def test_select_best(self):
        """Test selecting best schedule."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        estimates = self.manager.estimate_costs(candidates, self.hardware_resource_model)
        
        # Mock oracle that returns 0.0 (perfect match)
        def oracle(candidate):
            return 0.0
        
        results = self.manager.validate(candidates, oracle)
        best = self.manager.select_best(candidates, estimates, results)
        
        self.assertIsNotNone(best)
        self.assertIsInstance(best, CandidateSchedule)
    
    def test_search_metadata(self):
        """Test search metadata."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        estimates = self.manager.estimate_costs(candidates, self.hardware_resource_model)
        
        # Mock oracle that returns 0.0 (perfect match)
        def oracle(candidate):
            return 0.0
        
        results = self.manager.validate(candidates, oracle)
        
        metadata = self.manager.get_search_metadata()
        self.assertEqual(metadata["max_candidates"], 50)
        self.assertEqual(metadata["beam_width"], 5)
        self.assertEqual(metadata["num_candidates_generated"], len(candidates))
        self.assertEqual(metadata["num_candidates_validated"], len(results))
        self.assertEqual(metadata["num_candidates_passed"], len(results))
    
    def test_no_unbounded_search_space(self):
        """Test invariant: no unbounded search space."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        self.assertLessEqual(len(candidates), self.manager.max_candidates)
    
    def test_no_silent_numerical_changes(self):
        """Test invariant: no silent changes to numerical behavior."""
        candidates = self.manager.generate_candidates(self.operator_spec)
        
        # Mock oracle that returns 0.0 (perfect match)
        def oracle(candidate):
            return 0.0
        
        results = self.manager.validate(candidates, oracle)
        
        # All candidates should pass validation (no numerical changes)
        self.assertTrue(all(r.passed for r in results))
        self.assertTrue(all(r.max_error < 1e-6 for r in results))


if __name__ == "__main__":
    unittest.main()
