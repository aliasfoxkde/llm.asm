#!/usr/bin/env python3
"""Unit tests for paged KV block allocator."""

import unittest

from block_allocator import BlockAllocator


class TestBlockAllocator(unittest.TestCase):
    """Test block allocator with explicit leases."""

    def setUp(self):
        """Set up test fixtures."""
        self.allocator = BlockAllocator(num_blocks=10)

    def test_initial_state(self):
        """Test initial allocator state."""
        self.assertEqual(self.allocator.get_free_count(), 10)
        self.assertEqual(self.allocator.get_allocated_count(), 0)

    def test_allocate_block(self):
        """Test basic block allocation."""
        block_id = self.allocator.allocate_block()
        self.assertIsNotNone(block_id)
        assert block_id is not None
        assert block_id is not None
        self.assertEqual(self.allocator.get_free_count(), 9)
        self.assertEqual(self.allocator.get_allocated_count(), 1)
        self.assertEqual(self.allocator.get_ref_count(block_id), 1)

    def test_allocate_all_blocks(self):
        """Test allocating all blocks."""
        for _i in range(10):
            block_id = self.allocator.allocate_block()
            self.assertIsNotNone(block_id)

        self.assertEqual(self.allocator.get_free_count(), 0)
        self.assertEqual(self.allocator.get_allocated_count(), 10)

        # Next allocation should fail
        block_id = self.allocator.allocate_block()
        self.assertIsNone(block_id)

    def test_free_block(self):
        """Test basic block freeing."""
        block_id = self.allocator.allocate_block()
        assert block_id is not None
        self.assertEqual(self.allocator.get_ref_count(block_id), 1)

        freed = self.allocator.free_block(block_id)
        self.assertTrue(freed)
        self.assertEqual(self.allocator.get_free_count(), 10)
        self.assertEqual(self.allocator.get_allocated_count(), 0)

    def test_free_block_with_multiple_refs(self):
        """Test freeing block with multiple references."""
        block_id = self.allocator.allocate_block()
        assert block_id is not None
        self.allocator.block_pool[block_id].ref_count = 3

        # First free should not actually free
        freed = self.allocator.free_block(block_id)
        self.assertFalse(freed)
        self.assertEqual(self.allocator.get_ref_count(block_id), 2)

        # Second free should not actually free
        freed = self.allocator.free_block(block_id)
        self.assertFalse(freed)
        self.assertEqual(self.allocator.get_ref_count(block_id), 1)

        # Third free should free
        freed = self.allocator.free_block(block_id)
        self.assertTrue(freed)
        self.assertEqual(self.allocator.get_free_count(), 10)

    def test_share_prefix(self):
        """Test prefix sharing."""
        # Allocate some blocks
        block_ids = []
        for _i in range(3):
            block_id = self.allocator.allocate_block()
            assert block_id is not None
            block_ids.append(block_id)

        # Share prefix with new request
        success = self.allocator.share_prefix(block_ids, "request_1")
        self.assertTrue(success)

        # Check reference counts
        for block_id in block_ids:
            self.assertEqual(self.allocator.get_ref_count(block_id), 2)

        # Check block table
        block_table = self.allocator.get_block_table("request_1")
        self.assertIsNotNone(block_table)
        assert block_table is not None
        self.assertEqual(len(block_table), 3)

    def test_evict_prefix(self):
        """Test prefix eviction."""
        # Allocate and share prefix
        block_ids = []
        for _i in range(3):
            block_id = self.allocator.allocate_block()
            assert block_id is not None
            block_ids.append(block_id)

        self.allocator.share_prefix(block_ids, "request_1")

        # Evict prefix
        success = self.allocator.evict_prefix(block_ids)
        self.assertTrue(success)

        # Check reference counts (should be back to 1)
        for block_id in block_ids:
            self.assertEqual(self.allocator.get_ref_count(block_id), 1)

    def test_create_request(self):
        """Test request creation."""
        request = self.allocator.create_request("request_1", sequence_length=5)
        self.assertIsNotNone(request)
        assert request is not None
        self.assertEqual(request.request_id, "request_1")
        self.assertEqual(len(request.block_table), 5)
        self.assertEqual(len(request.allocated_blocks), 5)
        self.assertEqual(self.allocator.get_allocated_count(), 5)

    def test_create_duplicate_request(self):
        """Test creating duplicate request fails."""
        request1 = self.allocator.create_request("request_1", sequence_length=5)
        self.assertIsNotNone(request1)

        request2 = self.allocator.create_request("request_1", sequence_length=5)
        self.assertIsNone(request2)

    def test_create_request_insufficient_blocks(self):
        """Test request creation with insufficient blocks."""
        request = self.allocator.create_request("request_1", sequence_length=15)
        self.assertIsNone(request)
        self.assertEqual(self.allocator.get_allocated_count(), 0)

    def test_free_request(self):
        """Test request freeing."""
        self.allocator.create_request("request_1", sequence_length=5)
        self.assertEqual(self.allocator.get_allocated_count(), 5)

        success = self.allocator.free_request("request_1")
        self.assertTrue(success)
        self.assertEqual(self.allocator.get_allocated_count(), 0)

    def test_free_nonexistent_request(self):
        """Test freeing nonexistent request fails."""
        success = self.allocator.free_request("request_1")
        self.assertFalse(success)

    def test_get_block_table(self):
        """Test getting block table."""
        self.allocator.create_request("request_1", sequence_length=5)
        block_table = self.allocator.get_block_table("request_1")
        self.assertIsNotNone(block_table)
        assert block_table is not None
        self.assertEqual(len(block_table), 5)

    def test_get_block_table_nonexistent(self):
        """Test getting block table for nonexistent request."""
        block_table = self.allocator.get_block_table("request_1")
        self.assertIsNone(block_table)

    def test_no_use_after_free(self):
        """Test invariant: no use-after-free."""
        block_id = self.allocator.allocate_block()
        assert block_id is not None
        self.allocator.free_block(block_id)

        # Block should be in free list
        self.assertIn(block_id, self.allocator.free_list)

        # Allocating again should reuse the block
        new_block_id = self.allocator.allocate_block()
        # Allocating again should reuse a block from the free list
        new_block_id = self.allocator.allocate_block()
        self.assertIsNotNone(new_block_id)
        self.assertIn(new_block_id, range(self.allocator.num_blocks))

    def test_no_stale_block_table(self):
        """Test invariant: no stale block table."""
        request = self.allocator.create_request("request_1", sequence_length=5)
        assert request is not None

        # Block table should be consistent with allocated blocks
        self.assertEqual(len(request.block_table), len(request.allocated_blocks))

        # All blocks in block table should be allocated
        for block_id in request.block_table.values():
            ref_count = self.allocator.get_ref_count(block_id)
            assert ref_count is not None
            self.assertGreater(ref_count, 0)

    def test_negative_num_blocks_raises(self):
        """Test that negative num_blocks raises ValueError."""
        with self.assertRaises(ValueError):
            BlockAllocator(num_blocks=-1)

    def test_free_already_free_block(self):
        """Test freeing an already-free block returns False."""
        block_id = self.allocator.allocate_block()
        assert block_id is not None
        self.allocator.free_block(block_id)
        # Freeing again should return False
        result = self.allocator.free_block(block_id)
        self.assertFalse(result)

    def test_evict_nonexistent_block(self):
        """Test evicting a block not in pool returns False."""
        result = self.allocator.evict_prefix([999])
        self.assertFalse(result)

    def test_get_ref_count_nonexistent_block(self):
        """Test getting ref count for nonexistent block returns None."""
        result = self.allocator.get_ref_count(999)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
