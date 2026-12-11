# U4.7 — Prototype candidates

**Task:** U4.7 — Select no more than three future prototype candidates  
**Date:** 2026-12-08  
**Evidence class:** source-inspected from U4.6 transfer matrix

## Executive summary

Based on the cross-project transfer matrix, I recommend **three prototype candidates** ranked by likely benefit, hardware availability, complexity, correctness risk and active-task overlap. All proposals are explicitly non-blocking; they do not create another runtime backlog for low-value ideas.

## Candidate 1: Paged KV with explicit leases

### Rationale

**Likely benefit:** High — enables prefix sharing, dynamic block allocation and continuous batching  
**Hardware availability:** High — RTX 5060 Ti and V100 both support  
**Complexity:** Medium — lease-tracking pattern is well-understood  
**Correctness risk:** Medium — use-after-free and prefix aliasing are preventable  
**Active-task overlap:** Low — future serving work, does not collide with active P3

### Mathematical contract

**State:**
- Block pool: fixed-size blocks (pages) independent of request length
- Block table: logical sequence position → physical block
- Reference count: per-block usage count
- Free list: available blocks

**Invariants:**
- No use-after-free: block freed only when reference count = 0
- No prefix aliasing: shared prefix computed identically (same model, same positions)
- No stale block table: block table consistent with computed-token positions

**Operations:**
- `allocate_block()`: allocate from free list, increment reference count
- `free_block(block_id)`: decrement reference count, add to free list if 0
- `share_prefix(prefix_blocks, new_request)`: increment reference counts
- `evict_prefix(prefix_blocks)`: decrement reference counts, free if 0

### Validation plan

**Oracle:** llama.cpp reference implementation, NumPy oracle  
**Workload:** Prompt-to-token parity on pinned artifact and target  
**Hardware:** RTX 5060 Ti, V100  
**Acceptance:** Bit-exact or tolerance-bounded results for same model/prompt

### Prerequisites

- P3.8 (cache leases) completed
- P3.10 (residency metadata) completed
- Design review for owns/must-not-know boundaries

## Candidate 2: DFlash/DSpark speculative decoding

### Rationale

**Likely benefit:** High — enables faster inference with quality guarantees  
**Hardware availability:** High — RTX 5060 Ti and V100 both support  
**Complexity:** High — probabilistic acceptance/rejection and state mutation are subtle  
**Correctness risk:** High — confused algorithm IDs and incorrect probability are preventable but subtle  
**Active-task overlap:** Medium — PR #1/#2 own research/implementation, but mathematical specification is independent

### Mathematical contract

**State:**
- Draft model: separate small model or head
- Target hidden states: captured from target model
- Draft buffer: proposed tokens
- Acceptance state: accepted/rejected per draft token

**Invariants:**
- No confused algorithm IDs: explicit algorithm family (DFlash2, DSpark, EAGLE-3, n-gram)
- No incorrect probability: probabilistic acceptance/rejection follows documented rules
- No state mutation: rejected drafts rollback to target state

**Operations:**
- `generate_draft(target_hidden_states)`: produce draft tokens
- `verify_draft(draft_tokens, target_logits)`: accept/reject per algorithm
- `rollback(rejected_drafts)`: restore target state

**Acceptance rules:**
- Greedy: accept if draft token == target argmax
- Probabilistic: accept with probability P(draft) / P(target)
- Rejection sampling: resample from target if rejected

### Validation plan

**Oracle:** llama.cpp reference implementation, NumPy oracle  
**Workload:** Prompt-to-token parity and quality on pinned artifact and target  
**Hardware:** RTX 5060 Ti, V100  
**Acceptance:** Distribution-correct output even when draft tokens are accepted or rejected

### Prerequisites

- PR #1/#2 research completed
- Design review for algorithm family metadata schemas
- Independent specification of acceptance rules

## Candidate 3: Kernel search with BEAM

### Rationale

**Likely benefit:** Medium — enables schedule optimization for specific workloads  
**Hardware availability:** High — RTX 5060 Ti and V100 both support  
**Complexity:** High — BEAM search and hardware resource modeling are complex  
**Correctness risk:** Medium — local microbenchmark winner may fail integrated workload  
**Active-task overlap:** Low — separate future kernel-tuning phase

### Mathematical contract

**State:**
- Candidate schedules: tile/split/warp layouts
- Hardware resource model: register/shared-memory costs
- Deterministic oracle: small reference implementation

**Invariants:**
- No promote local microbenchmark winner that fails integrated workload
- No silent changes to numerical behavior
- No unbounded search space

**Operations:**
- `generate_candidates()`: produce candidate tile/split/warp layouts
- `estimate_costs(candidate)`: estimate register/shared-memory costs
- `validate(candidate, oracle)`: compare with deterministic oracle
- `select_best(candidates)`: select schedule with best cost/quality tradeoff

### Validation plan

**Oracle:** tinygrad prototyping oracle, llama.cpp reference implementation  
**Workload:** Isolated operator parity, model-backed slice parity  
**Hardware:** RTX 5060 Ti, V100  
**Acceptance:** Bit-exact or tolerance-bounded results for same operator/model

### Prerequisites

- P1 (operator validation) completed
- P2/P3 (GPU/memory work) completed
- Design review for eligibility criteria

## Rejected candidates

### NPU delegation

**Rationale:** Defer — P6 mobile feasibility track owns this area. Extract pattern, do not add dependency. Hardware availability is low (Snapdragon 6 Gen 3 not in current target set).

### Wholesale SASS backend

**Rationale:** Reject — no measured advantage justifies the extra codegen, validation and hardware support matrix. PTX remains primary.

## Summary

| Candidate | Benefit | Availability | Complexity | Risk | Overlap | Recommendation |
|---|---|---|---|---|---|---|
| Paged KV with leases | High | High | Medium | Medium | Low | **Prototype** |
| DFlash/DSpark speculative | High | High | High | High | Medium | **Prototype** |
| Kernel search with BEAM | Medium | High | High | Medium | Low | **Prototype** |
| NPU delegation | Low | Low | High | High | High | **Defer** |
| Wholesale SASS | Low | Low | Very High | Very High | High | **Reject** |

### Evidence class

All claims in this document are **source-inspected** from U4.6 transfer matrix. No independent reproduction or runtime observation was performed.
