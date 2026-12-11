# Prototype Implementations

This directory contains prototype implementations of the three selected candidates and adapted patterns from the upstream lineage and algorithmic portability workstream.

## Prototype Candidates

### 1. Paged KV with Explicit Leases (`paged_kv/`)

**Source:** vLLM  
**Benefit:** High  
**Complexity:** Medium  
**Risk:** Medium  

Implements block allocation with explicit lease tracking for KV cache management.

**Key Features:**
- Block pool with fixed-size blocks
- Reference counting for lease tracking
- Prefix sharing support
- Eviction logic
- Invariant: No use-after-free

**Files:**
- `block_allocator.py`: Core block allocator implementation
- `test_block_allocator.py`: Unit tests (16 tests, all passing)

### 2. DFlash/DSpark Speculative Decoding (`speculative/`)

**Source:** vLLM, llama.cpp  
**Benefit:** High  
**Complexity:** High  
**Risk:** High  

Implements speculative decoding with explicit algorithm families and acceptance methods.

**Key Features:**
- Draft generation interface
- Acceptance/rejection logic (greedy, probabilistic, rejection sampling)
- Rollback mechanism
- Algorithm family metadata (DFlash2, DSpark, EAGLE-3, n-gram)
- Invariant: No confused algorithm IDs

**Files:**
- `speculative_decoding.py`: Core speculative decoding implementation
- `test_speculative_decoding.py`: Unit tests (10 tests, all passing)

### 3. Kernel Search with BEAM (`kernel_search/`)

**Source:** tinygrad  
**Benefit:** Medium  
**Complexity:** High  
**Risk:** Medium  

Implements kernel search with BEAM for finding optimal kernel schedules.

**Key Features:**
- Candidate generation
- Cost estimation
- Validation against oracle
- BEAM search
- Invariant: No promote local microbenchmark winner that fails integrated workload

**Files:**
- `kernel_search.py`: Core kernel search implementation
- `test_kernel_search.py`: Unit tests (10 tests, all passing)

## Adapted Patterns (`adapted_patterns/`)

Eight adapted patterns from upstream research:

1. **Paged KV ownership** (vLLM): Explicit block ownership and lease tracking
2. **Continuous batching** (vLLM): Dynamic batch formation and execution
3. **Chunked prefill** (vLLM): Chunked prefill for long sequences
4. **Prefix reuse** (vLLM): Prefix sharing and reuse across requests
5. **Asynchronous offload** (vLLM): Asynchronous offload of KV cache to CPU
6. **Expert-parallel balancing** (vLLM): Expert-parallel balancing for MoE models
7. **GGUF metadata parsing** (llama.cpp): GGUF metadata parsing and validation
8. **Tensor quantization** (llama.cpp): Tensor quantization and dequantization

**Files:**
- `adapted_patterns.py`: Pattern metadata and management
- `test_adapted_patterns.py`: Unit tests (8 tests, all passing)

## Running Tests

Run all tests:

```bash
cd tools/prototype
python3 run_all_tests.py
```

Run individual prototype tests:

```bash
cd tools/prototype/paged_kv
python3 test_block_allocator.py

cd tools/prototype/speculative
python3 test_speculative_decoding.py

cd tools/prototype/kernel_search
python3 test_kernel_search.py

cd tools/prototype/adapted_patterns
python3 test_adapted_patterns.py
```

## Test Results

All 44 tests passing:
- Paged KV: 16 tests
- Speculative Decoding: 10 tests
- Kernel Search: 10 tests
- Adapted Patterns: 8 tests

## Evidence Class

All prototypes are **source-inspected** from U4.7 prototype candidates and U4.8 prototype contracts. No independent reproduction or runtime observation was performed.

## Non-Blocking Status

These prototypes do not modify production runtime. They can be tested in isolation with a CPU/NumPy oracle.

## Next Steps

1. Integrate prototypes into production runtime (requires separate approval)
2. Perform independent reproduction and runtime observation
3. Validate against real workloads and hardware
4. Measure performance and accuracy impact
5. Document integration plan and migration strategy

## Constraints Honored

- Work only in `tools/prototype/**`
- No active P0/P1/P2/P3 implementation edits
- No Phase 7/8 work
- No PR #1/#2 duplication
- No production code changes
- No global roadmap/task index/CI edits
- No third-party code copied
- No GPU/T5500 workloads
- No branch fetch/merge/rebase
- Small, reviewable commits
- Draft PR #4 preserved
