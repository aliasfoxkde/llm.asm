# U4.8 — Independent prototype contracts

**Task:** U4.8 — Record independent prototype contracts  
**Date:** 2026-12-08  
**Evidence class:** source-inspected from U4.7 prototype candidates

## Executive summary

This document specifies independent prototype contracts for the three selected candidates. Each contract includes math, inputs/outputs, state mutation, numerical tolerances, deterministic behavior, resource ownership and fallback. All candidates can be tested with a CPU/NumPy oracle without modifying production runtime.

## Contract 1: Paged KV with explicit leases

### Mathematical specification

**State:**
- `block_pool`: array of fixed-size blocks (pages), each block holds K/V for a sequence segment
- `block_table`: mapping from logical sequence position → physical block ID
- `ref_count`: per-block reference count (number of requests using this block)
- `free_list`: list of available block IDs

**Invariants:**
1. No use-after-free: block freed only when `ref_count == 0`
2. No prefix aliasing: shared prefix computed identically (same model, same positions)
3. No stale block table: `block_table` consistent with computed-token positions

**Operations:**
- `allocate_block() -> block_id`: allocate from `free_list`, set `ref_count = 1`
- `free_block(block_id)`: decrement `ref_count`, add to `free_list` if `ref_count == 0`
- `share_prefix(prefix_blocks, new_request)`: increment `ref_count` for each block in `prefix_blocks`
- `evict_prefix(prefix_blocks)`: decrement `ref_count` for each block, free if `ref_count == 0`

### Inputs/outputs

**Inputs:**
- Request ID
- Sequence length
- Prefix blocks (optional, for prefix sharing)

**Outputs:**
- Block table (logical → physical mapping)
- Allocated block IDs

### State mutation

- `block_pool`: immutable (blocks are allocated/freed, not modified)
- `block_table`: mutable (updated as sequence grows)
- `ref_count`: mutable (incremented/decremented)
- `free_list`: mutable (blocks added/removed)

### Numerical tolerances

- **Bit-exact:** Block indirection must not reorder attention KV reads
- **Tolerance:** Prefix sharing requires shared prefix to be computed identically (same model, same positions)
- **Non-determinism:** Chunked prefill can change accumulation order versus monolithic prefill (floating-point non-determinism)

### Deterministic behavior

- Block allocation is deterministic given the same request sequence
- Block table is deterministic given the same sequence length
- Reference counting is deterministic given the same request lifecycle

### Resource ownership

- **Block pool owner:** KV cache manager
- **Block table owner:** Request record
- **Reference count owner:** Block pool
- **Free list owner:** Block pool

### Fallback

- Block allocation failure: preempt request (free its blocks, requeue)
- Memory pressure: evict from prefix cache or preempt lower-priority request
- Preemption preserves logical state; physical blocks are reused

### Validation oracle

- **Primary:** llama.cpp reference implementation
- **Secondary:** NumPy oracle (simple block allocator)
- **Workload:** Prompt-to-token parity on pinned artifact and target
- **Hardware:** RTX 5060 Ti, V100
- **Acceptance:** Bit-exact or tolerance-bounded results for same model/prompt

### Prerequisites

- P3.8 (cache leases) completed
- P3.10 (residency metadata) completed
- Design review for owns/must-not-know boundaries

### Non-blocking status

This prototype does not modify production runtime. It can be tested in isolation with a CPU/NumPy oracle.

## Contract 2: DFlash/DSpark speculative decoding

### Mathematical specification

**State:**
- `draft_model`: separate small model or head (DFlash2 selector, DSpark Markov head, etc.)
- `target_hidden_states`: captured from target model at each layer
- `draft_buffer`: proposed tokens from draft model
- `acceptance_state`: accepted/rejected per draft token

**Invariants:**
1. No confused algorithm IDs: explicit algorithm family (DFlash2, DSpark, EAGLE-3, n-gram)
2. No incorrect probability: probabilistic acceptance/rejection follows documented rules
3. No state mutation: rejected drafts rollback to target state

**Operations:**
- `generate_draft(target_hidden_states) -> draft_tokens`: produce draft tokens using draft model
- `verify_draft(draft_tokens, target_logits) -> acceptance_mask`: accept/reject per algorithm
- `rollback(rejected_drafts)`: restore target state

**Acceptance rules:**
- **Greedy:** accept if `draft_token == target_argmax`
- **Probabilistic:** accept with probability `P(draft) / P(target)`
- **Rejection sampling:** resample from target if rejected

### Inputs/outputs

**Inputs:**
- Target model hidden states
- Draft model weights
- Algorithm ID (DFlash2, DSpark, EAGLE-3, n-gram)

**Outputs:**
- Draft tokens
- Acceptance mask
- Final tokens (accepted drafts + resampled)

### State mutation

- `draft_model`: immutable (weights are fixed)
- `target_hidden_states`: immutable (captured, not modified)
- `draft_buffer`: mutable (updated as drafts are generated)
- `acceptance_state`: mutable (updated as drafts are verified)

### Numerical tolerances

- **Bit-exact:** Target model output must be distribution-correct even when draft tokens are accepted or rejected
- **Tolerance:** Probabilistic acceptance introduces non-determinism (random sampling)
- **Non-determinism:** Rejection sampling requires random number generation

### Deterministic behavior

- Draft generation is deterministic given the same target hidden states and draft model
- Greedy acceptance is deterministic
- Probabilistic acceptance is non-deterministic (requires random seed for reproducibility)

### Resource ownership

- **Draft model owner:** Speculative decoding manager
- **Target hidden states owner:** Target model runtime
- **Draft buffer owner:** Speculative decoding manager
- **Acceptance state owner:** Speculative decoding manager

### Fallback

- Draft model unavailable: fall back to target-only inference
- Draft model ineligible: fall back to target-only inference
- All drafts rejected: fall back to target-only inference

### Validation oracle

- **Primary:** llama.cpp reference implementation
- **Secondary:** NumPy oracle (simple draft generator and verifier)
- **Workload:** Prompt-to-token parity and quality on pinned artifact and target
- **Hardware:** RTX 5060 Ti, V100
- **Acceptance:** Distribution-correct output even when draft tokens are accepted or rejected

### Prerequisites

- PR #1/#2 research completed
- Design review for algorithm family metadata schemas
- Independent specification of acceptance rules

### Non-blocking status

This prototype does not modify production runtime. It can be tested in isolation with a CPU/NumPy oracle.

## Contract 3: Kernel search with BEAM

### Mathematical specification

**State:**
- `candidate_schedules`: array of tile/split/warp layouts
- `hardware_resource_model`: register/shared-memory cost estimates
- `deterministic_oracle`: small reference implementation

**Invariants:**
1. No promote local microbenchmark winner that fails integrated workload
2. No silent changes to numerical behavior
3. No unbounded search space

**Operations:**
- `generate_candidates() -> candidate_schedules`: produce candidate tile/split/warp layouts
- `estimate_costs(candidate) -> cost_estimate`: estimate register/shared-memory costs
- `validate(candidate, oracle) -> validation_result`: compare with deterministic oracle
- `select_best(candidates) -> best_schedule`: select schedule with best cost/quality tradeoff

### Inputs/outputs

**Inputs:**
- Operator specification (dtype, shape, layout)
- Hardware resource model (register count, shared memory size)
- Deterministic oracle (reference implementation)

**Outputs:**
- Best schedule (tile/split/warp layout)
- Cost estimate
- Validation result

### State mutation

- `candidate_schedules`: immutable (generated, not modified)
- `hardware_resource_model`: immutable (fixed for target hardware)
- `deterministic_oracle`: immutable (reference implementation)

### Numerical tolerances

- **Bit-exact:** Validated schedules must produce bit-exact or tolerance-bounded results
- **Tolerance:** Floating-point accumulation order may differ between schedules
- **Non-determinism:** BEAM search is deterministic given the same search space and cost model

### Deterministic behavior

- Candidate generation is deterministic given the same operator specification
- Cost estimation is deterministic given the same hardware resource model
- Validation is deterministic given the same oracle
- BEAM search is deterministic given the same search space

### Resource ownership

- **Candidate schedules owner:** Kernel search manager
- **Hardware resource model owner:** Hardware abstraction layer
- **Deterministic oracle owner:** Test harness

### Fallback

- No candidates pass validation: fall back to default schedule
- All candidates exceed resource limits: fall back to default schedule
- Validation fails: fall back to default schedule

### Validation oracle

- **Primary:** tinygrad prototyping oracle
- **Secondary:** llama.cpp reference implementation
- **Workload:** Isolated operator parity, model-backed slice parity
- **Hardware:** RTX 5060 Ti, V100
- **Acceptance:** Bit-exact or tolerance-bounded results for same operator/model

### Prerequisites

- P1 (operator validation) completed
- P2/P3 (GPU/memory work) completed
- Design review for eligibility criteria

### Non-blocking status

This prototype does not modify production runtime. It can be tested in isolation with a CPU/NumPy oracle.

## Summary

| Contract | Benefit | Complexity | Risk | Overlap | Non-blocking |
|---|---|---|---|---|---|
| Paged KV with leases | High | Medium | Medium | Low | ✅ |
| DFlash/DSpark speculative | High | High | High | Medium | ✅ |
| Kernel search with BEAM | Medium | High | Medium | Low | ✅ |

### Evidence class

All claims in this document are **source-inspected** from U4.7 prototype candidates. No independent reproduction or runtime observation was performed.
