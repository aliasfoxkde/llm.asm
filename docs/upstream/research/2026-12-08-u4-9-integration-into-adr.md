# U4.9 — Integration into U3 ADR

**Task:** U4.9 — Integrate conclusions into U3 ADR  
**Date:** 2026-12-08  
**Evidence class:** source-inspected from U4.1-U4.8 deep-dives and prototype contracts

## Executive summary

This document integrates the algorithmic research conclusions (U4.1-U4.8) into the U3 architecture decision record. It updates keep/adapt/prototype/defer/reject decisions and the long-term architecture roadmap. Each accepted idea has an owner, prerequisites, proof plan and conflict check.

## Integrated decisions

### Decision 1: Paged KV with explicit leases

**Disposition:** **Prototype**  
**Owner:** Future serving work (does not collide with active P3)  
**Prerequisites:**
- P3.8 (cache leases) completed
- P3.10 (residency metadata) completed
- Design review for owns/must-not-know boundaries

**Proof plan:**
- Implement block allocator with lease-tracking in isolation
- Validate against llama.cpp reference implementation
- Test prompt-to-token parity on pinned artifact and target
- Hardware: RTX 5060 Ti, V100

**Conflict check:**
- No collision with active P3 (P3.8/P3.10/P3.13 own implementation)
- Extract lease-tracking pattern, do not create parallel implementation
- Future serving work owns batching; KV-cache work owns block management

**Source:** U4.2 (vLLM), U4.6 (transfer matrix), U4.7 (prototype candidates), U4.8 (contract)

### Decision 2: DFlash/DSpark speculative decoding

**Disposition:** **Prototype**  
**Owner:** PR #1/#2 and speculative roadmap (research/implementation)  
**Prerequisites:**
- PR #1/#2 research completed
- Design review for algorithm family metadata schemas
- Independent specification of acceptance rules

**Proof plan:**
- Implement mathematical specification in isolation
- Validate against llama.cpp reference implementation
- Test prompt-to-token parity and quality on pinned artifact and target
- Hardware: RTX 5060 Ti, V100

**Conflict check:**
- PR #1/#2 own research/implementation
- Extract mathematical acceptance rules, do not duplicate PR #1/#2 work
- Use llama.cpp and tinygrad as references for understanding block proposals and draft recovery

**Source:** U4.1 (Basalt), U4.3 (llama.cpp), U4.4 (tinygrad), U4.6 (transfer matrix), U4.7 (prototype candidates), U4.8 (contract)

### Decision 3: Kernel search with BEAM

**Disposition:** **Prototype**  
**Owner:** Separate future kernel-tuning phase  
**Prerequisites:**
- P1 (operator validation) completed
- P2/P3 (GPU/memory work) completed
- Design review for eligibility criteria

**Proof plan:**
- Implement BEAM search in isolation using tinygrad as prototyping oracle
- Validate against llama.cpp reference implementation
- Test isolated operator parity and model-backed slice parity
- Hardware: RTX 5060 Ti, V100

**Conflict check:**
- Separate future kernel-tuning phase
- Use tinygrad as prototyping oracle, do not import tensor compiler
- Extract schedule optimization principles, do not create parallel implementation

**Source:** U4.4 (tinygrad), U4.6 (transfer matrix), U4.7 (prototype candidates), U4.8 (contract)

### Decision 4: NPU delegation

**Disposition:** **Defer**  
**Owner:** P6 mobile feasibility track  
**Prerequisites:** None (deferred)

**Proof plan:** None (deferred)

**Conflict check:**
- P6 mobile feasibility track owns this area
- Extract out-of-tree accelerator plugin pattern, do not add LiteRT as dependency
- Hardware availability is low (Snapdragon 6 Gen 3 not in current target set)

**Source:** U4.5 (LiteRT), U4.6 (transfer matrix)

### Decision 5: Wholesale SASS backend

**Disposition:** **Reject**  
**Owner:** None (rejected)  
**Prerequisites:** None (rejected)

**Proof plan:** None (rejected)

**Conflict check:**
- No measured advantage justifies the extra codegen, validation and hardware support matrix
- PTX remains primary
- Selectively reimplement algorithmic improvements sourced from SASS/other engines

**Source:** U2 (backend compatibility matrix), U3 (selective-port readiness)

## Adapted patterns (no prototype required)

### Pattern 1: Owns/must-not-know boundaries

**Source:** U4.2 (vLLM)  
**Owner:** P3.8/P3.10/P3.13  
**Action:** Extract as design checklist for component boundaries

### Pattern 2: Scheduler/worker/manager separation

**Source:** U4.2 (vLLM)  
**Owner:** P3.8/P3.10/P3.13  
**Action:** Extract separation pattern (scheduler decides, worker transfers, manager tracks state)

### Pattern 3: Expert cache + CPU share

**Source:** U4.1 (Basalt), U4.3 (llama.cpp)  
**Owner:** P3.8/P3.10/P3.13  
**Action:** Extract design reference, no parallel implementation

### Pattern 4: Direct-I/O staging

**Source:** U4.3 (llama.cpp)  
**Owner:** P3.13  
**Action:** Derive fork values from measured hardware

### Pattern 5: Adaptive placement

**Source:** U4.1 (Basalt)  
**Owner:** P3  
**Action:** Extract policy principles (profile prior plus decayed live counters)

### Pattern 6: Quantized artifact schema

**Source:** U4.3 (llama.cpp), upstream  
**Owner:** Existing model format / runtime work  
**Action:** Use as portable oracle for format validation

### Pattern 7: Staged kernel specialization

**Source:** U4.4 (tinygrad)  
**Owner:** P1, P2, P3  
**Action:** Extract eligibility criteria (shape/type/device)

### Pattern 8: Fail-closed NPU metadata

**Source:** U4.5 (LiteRT-LM)  
**Owner:** P6 mobile feasibility track  
**Action:** Extract fail-closed approach (NPU paths disabled unless enabled by bundle metadata)

## Long-term architecture roadmap

### Phase 1: Complete active work (P0-P3)

- P0.19b.2: CPU-only Qwen4/Inkling quality pilot
- P1.439: SSSE3 IQ4_NL×Q8_0 candidate
- P2/P3: PTX/Volta/GPU-memory work
- P3.8/P3.10/P3.13: Cache leases, residency metadata, staging/promotion

### Phase 2: Prototype selected candidates

- Prototype 1: Paged KV with explicit leases (after P3.8/P3.10)
- Prototype 2: DFlash/DSpark speculative decoding (after PR #1/#2 research)
- Prototype 3: Kernel search with BEAM (after P1/P2/P3)

### Phase 3: Integrate prototypes

- Integrate paged KV into serving work
- Integrate speculative decoding into runtime
- Integrate kernel search into kernel-tuning phase

### Phase 4: Future work

- P6 mobile feasibility track (NPU delegation, deferred)
- Separate future kernel-tuning phase (BEAM search)
- Future serving work (batching, continuous batching)

## Summary

| Decision | Disposition | Owner | Prerequisites | Conflict check |
|---|---|---|---|---|
| Paged KV with leases | Prototype | Future serving work | P3.8/P3.10 | No collision with P3 |
| DFlash/DSpark speculative | Prototype | PR #1/#2 | PR #1/#2 research | Extract rules, no duplication |
| Kernel search with BEAM | Prototype | Future kernel-tuning | P1/P2/P3 | Use tinygrad as oracle |
| NPU delegation | Defer | P6 mobile feasibility | None | Extract pattern, no dependency |
| Wholesale SASS | Reject | None | None | PTX remains primary |

### Evidence class

All claims in this document are **source-inspected** from U4.1-U4.8 deep-dives and prototype contracts. No independent reproduction or runtime observation was performed.
