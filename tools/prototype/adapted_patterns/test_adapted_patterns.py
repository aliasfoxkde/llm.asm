#!/usr/bin/env python3
"""Unit tests for adapted patterns."""

import unittest

from adapted_patterns import AdaptedPatternManager


class TestAdaptedPatterns(unittest.TestCase):
    """Test adapted patterns from upstream research."""

    def setUp(self):
        """Set up test fixtures."""
        self.manager = AdaptedPatternManager()

    def test_pattern_count(self):
        """Test pattern count."""
        self.assertEqual(self.manager.get_pattern_count(), 8)

    def test_source_count(self):
        """Test source count."""
        self.assertEqual(self.manager.get_source_count(), 2)

    def test_get_pattern(self):
        """Test getting pattern by ID."""
        pattern = self.manager.get_pattern("paged_kv_ownership")
        self.assertIsNotNone(pattern)
        assert pattern is not None
        self.assertEqual(pattern.pattern_id, "paged_kv_ownership")
        self.assertEqual(pattern.source_project, "vLLM")
        self.assertEqual(pattern.implementation_status, "prototype")

    def test_get_nonexistent_pattern(self):
        """Test getting nonexistent pattern."""
        pattern = self.manager.get_pattern("nonexistent")
        self.assertIsNone(pattern)

    def test_list_patterns(self):
        """Test listing all patterns."""
        patterns = self.manager.list_patterns()
        self.assertEqual(len(patterns), 8)
        self.assertTrue(all(hasattr(p, "pattern_id") for p in patterns))
        self.assertTrue(all(hasattr(p, "source_project") for p in patterns))
        self.assertTrue(all(hasattr(p, "description") for p in patterns))
        self.assertTrue(all(hasattr(p, "implementation_status") for p in patterns))

    def test_get_patterns_by_source(self):
        """Test getting patterns by source project."""
        vllm_patterns = self.manager.get_patterns_by_source("vLLM")
        self.assertEqual(len(vllm_patterns), 6)

        llama_patterns = self.manager.get_patterns_by_source("llama.cpp")
        self.assertEqual(len(llama_patterns), 2)

        nonexistent_patterns = self.manager.get_patterns_by_source("nonexistent")
        self.assertEqual(len(nonexistent_patterns), 0)

    def test_pattern_metadata(self):
        """Test pattern metadata."""
        pattern = self.manager.get_pattern("continuous_batching")
        self.assertIsNotNone(pattern)
        assert pattern is not None
        self.assertEqual(pattern.pattern_id, "continuous_batching")
        self.assertEqual(pattern.source_project, "vLLM")
        self.assertIn("batch", pattern.description.lower())
        self.assertEqual(pattern.implementation_status, "prototype")

    def test_all_patterns_have_metadata(self):
        """Test that all patterns have complete metadata."""
        patterns = self.manager.list_patterns()
        for pattern in patterns:
            self.assertIsNotNone(pattern.pattern_id)
            self.assertIsNotNone(pattern.source_project)
            self.assertIsNotNone(pattern.description)
            self.assertIsNotNone(pattern.implementation_status)
            self.assertGreater(len(pattern.pattern_id), 0)
            self.assertGreater(len(pattern.source_project), 0)
            self.assertGreater(len(pattern.description), 0)
            self.assertGreater(len(pattern.implementation_status), 0)


if __name__ == "__main__":
    unittest.main()
