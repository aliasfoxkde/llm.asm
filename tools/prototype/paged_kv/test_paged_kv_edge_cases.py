#!/usr/bin/env python3
"""Edge case tests for paged KV block allocator."""

import unittest
from block_allocator import BlockAllocator


class TestBlockAllocatorEdgeCases(unittest.TestCase):
    """Test edge cases for block allocator."""

    def test_zero_blocks(self):
        """Test allocator with zero blocks."""
        allocator = BlockAllocator(num_blocks=0)
        self.assertEqual(allocator.get_free_count(), 0)
        self.assertEqual(allocator.get_allocated_count(), 0)
        
        block_id = allocator.allocate_block()
        self.assertIsNone(block_id)

    def test_invalid_block_free(self):
        """Test freeing invalid block."""
        allocator = BlockAllocator(num_blocks=10)
        result = allocator.free_block(999)
        self.assertFalse(result)

    def test_invalid_prefix_share(self):
        """Test sharing invalid prefix."""
        allocator = BlockAllocator(num_blocks=10)
        result = allocator.share_prefix([999], "test_request")
        self.assertFalse(result)

    def test_empty_prefix_share(self):
        """Test sharing empty prefix."""
        allocator = BlockAllocator(num_blocks=10)
        result = allocator.share_prefix([], "test_request")
        self.assertTrue(result)

    def test_multiple_shares_same_block(self):
        """Test multiple shares of same block."""
        allocator = BlockAllocator(num_blocks=10)
        block_id = allocator.allocate_block()
        
        # Share same block multiple times
        allocator.share_prefix([block_id], "request_1")
        allocator.share_prefix([block_id], "request_2")
        allocator.share_prefix([block_id], "request_3")
        
        # Should have ref_count = 4 (1 original + 3 shares)
        self.assertEqual(allocator.get_ref_count(block_id), 4)

    def test_free_all_blocks(self):
        """Test freeing all blocks."""
        allocator = BlockAllocator(num_blocks=5)
        
        # Allocate all blocks
        for i in range(5):
            allocator.allocate_block()
        
        self.assertEqual(allocator.get_free_count(), 0)
        
        # Free all blocks
        for i in range(5):
            allocator.free_block(i)
        
        self.assertEqual(allocator.get_free_count(), 5)


if __name__ == "__main__":
    unittest.main()