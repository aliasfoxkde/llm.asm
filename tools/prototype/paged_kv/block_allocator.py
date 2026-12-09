#!/usr/bin/env python3
"""Paged KV block allocator with explicit leases.

Implements the mathematical specification from U4.8 Contract 1:
- Block pool with fixed-size blocks
- Reference counting for lease tracking
- Prefix sharing support
- Eviction logic

Invariants:
1. No use-after-free: block freed only when ref_count == 0
2. No prefix aliasing: shared prefix computed identically
3. No stale block table: block_table consistent with computed-token positions
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Block:
    """A fixed-size block holding K/V for a sequence segment."""
    block_id: int
    ref_count: int = 0
    data: Optional[object] = None  # K/V data (opaque)


@dataclass
class RequestRecord:
    """Per-request state for block allocation."""
    request_id: str
    block_table: Dict[int, int] = field(default_factory=dict)  # logical -> physical
    allocated_blocks: List[int] = field(default_factory=list)


class BlockAllocator:
    """Block allocator with explicit lease tracking."""
    
    def __init__(self, num_blocks: int):
        """Initialize allocator with fixed number of blocks.
        
        Args:
            num_blocks: Number of blocks to allocate. Must be non-negative.
            
        Raises:
            ValueError: If num_blocks is negative.
        """
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be non-negative, got {num_blocks}")
        
        self.num_blocks = num_blocks
        self.block_pool: Dict[int, Block] = {
            i: Block(block_id=i) for i in range(num_blocks)
        }
        self.free_list: List[int] = list(range(num_blocks))
        self.requests: Dict[str, RequestRecord] = {}
    
    def allocate_block(self) -> Optional[int]:
        """Allocate a block from the free list.
        
        Returns:
            Block ID if successful, None if no blocks available.
        """
        if not self.free_list:
            return None
        
        block_id = self.free_list.pop(0)
        self.block_pool[block_id].ref_count = 1
        return block_id
    
    def free_block(self, block_id: int) -> bool:
        """Free a block by decrementing its reference count.
        
        Returns:
            True if block was freed (ref_count reached 0), False otherwise.
        """
        if block_id not in self.block_pool:
            return False
        
        block = self.block_pool[block_id]
        if block.ref_count <= 0:
            return False
        
        block.ref_count -= 1
        if block.ref_count == 0:
            self.free_list.append(block_id)
            return True
        
        return False
    
    def share_prefix(self, prefix_blocks: List[int], request_id: str) -> bool:
        """Share prefix blocks with a new request.
        
        Increments reference count for each block in prefix_blocks.
        
        Returns:
            True if successful, False if any block is invalid.
        """
        for block_id in prefix_blocks:
            if block_id not in self.block_pool:
                return False
            self.block_pool[block_id].ref_count += 1
        
        # Record the shared prefix in the request
        if request_id not in self.requests:
            self.requests[request_id] = RequestRecord(request_id=request_id)
        
        request = self.requests[request_id]
        for i, block_id in enumerate(prefix_blocks):
            request.block_table[i] = block_id
            request.allocated_blocks.append(block_id)
        
        return True
    
    def evict_prefix(self, prefix_blocks: List[int]) -> bool:
        """Evict prefix blocks by decrementing reference counts.
        
        Returns:
            True if successful, False if any block is invalid.
        """
        for block_id in prefix_blocks:
            if block_id not in self.block_pool:
                return False
            self.free_block(block_id)
        
        return True
    
    def create_request(self, request_id: str, sequence_length: int) -> Optional[RequestRecord]:
        """Create a new request and allocate blocks for the sequence.
        
        Args:
            request_id: Unique request identifier.
            sequence_length: Number of tokens in the sequence.
        
        Returns:
            RequestRecord if successful, None if allocation failed.
        """
        if request_id in self.requests:
            return None  # Request already exists
        
        request = RequestRecord(request_id=request_id)
        
        # Allocate blocks for the sequence
        # Assume 1 block per token for simplicity (real implementation would use block size)
        for i in range(sequence_length):
            block_id = self.allocate_block()
            if block_id is None:
                # Allocation failed - rollback
                for allocated_id in request.allocated_blocks:
                    self.free_block(allocated_id)
                return None
            
            request.block_table[i] = block_id
            request.allocated_blocks.append(block_id)
        
        self.requests[request_id] = request
        return request
    
    def free_request(self, request_id: str) -> bool:
        """Free all blocks allocated to a request.
        
        Returns:
            True if successful, False if request not found.
        """
        if request_id not in self.requests:
            return False
        
        request = self.requests[request_id]
        for block_id in request.allocated_blocks:
            self.free_block(block_id)
        
        del self.requests[request_id]
        return True
    
    def get_block_table(self, request_id: str) -> Optional[Dict[int, int]]:
        """Get the block table for a request.
        
        Returns:
            Block table (logical -> physical) if request exists, None otherwise.
        """
        if request_id not in self.requests:
            return None
        
        return self.requests[request_id].block_table
    
    def get_ref_count(self, block_id: int) -> Optional[int]:
        """Get the reference count for a block.
        
        Returns:
            Reference count if block exists, None otherwise.
        """
        if block_id not in self.block_pool:
            return None
        
        return self.block_pool[block_id].ref_count
    
    def get_free_count(self) -> int:
        """Get the number of free blocks."""
        return len(self.free_list)
    
    def get_allocated_count(self) -> int:
        """Get the number of allocated blocks."""
        return self.num_blocks - len(self.free_list)