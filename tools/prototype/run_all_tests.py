#!/usr/bin/env python3
"""Run all prototype tests."""

import unittest
import sys
import os

def run_tests():
    """Run all prototype tests."""
    # Add prototype directories to path
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'paged_kv'))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'speculative'))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'kernel_search'))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'adapted_patterns'))
    
    # Discover and run tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test modules
    suite.addTests(loader.loadTestsFromName('test_block_allocator'))
    suite.addTests(loader.loadTestsFromName('test_speculative_decoding'))
    suite.addTests(loader.loadTestsFromName('test_kernel_search'))
    suite.addTests(loader.loadTestsFromName('test_adapted_patterns'))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()

if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
