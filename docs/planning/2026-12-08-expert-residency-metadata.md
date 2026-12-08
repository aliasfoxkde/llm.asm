# P3.10 — Expert residency metadata state machine

**Status:** standalone, thread-safe metadata state machine validated; no weight ownership, load backend, or inference scheduler integration.

## Identity and recorded metadata

An expert is identified by `(model_id, layer_index, expert_index)`. Each registered record preserves its byte size, opaque quantization/type ID, caller-defined eviction priority, generation, current tier, target tier/device during loading, lifecycle state and in-flight reference count. A raw type ID is recorded without assuming a decoder or format mapping. Device IDs are opaque and GPU device ID zero is valid; the tier distinguishes GPU placement from host/cold placement.

Registry and active-lease capacities are fixed at initialization. Registration fails on duplicate identities or exhausted entry capacity. Each successful acquisition consumes a unique bounded lease token. A copied or already released lease cannot decrement another caller's reference. Exhausted lease capacity returns busy. Registry operations are thread-safe; destruction is externally serialized and refuses to discard READY, LOADING, EVICTING or in-flight records.

## State transitions

| Current state | Operation | Next state | Contract |
|---|---|---|---|
| COLD / FAILED | begin load to HOST_RAM or GPU_VRAM | LOADING | target tier and device are visible in snapshots; GPU ID 0 is allowed |
| LOADING | finish load success | READY | target becomes current tier/device |
| LOADING | finish load failure | FAILED | caller first cleans any partial target allocation; current tier returns to COLD_FILE |
| READY | acquire / release lease | READY | leases pin the record; individual tokens are validated |
| READY with no references | begin move to another host/GPU tier | MOVING | a record with active references returns busy |
| MOVING | finish move success | READY | target becomes current tier/device |
| MOVING | finish move failure | READY | prior current tier/device is preserved |
| READY with no references | begin eviction | EVICTING | a record with active references returns busy |
| EVICTING | finish eviction success | COLD | caller has released the resident allocation |
| EVICTING | finish eviction failure | READY | prior current tier/device is preserved |

The priority field is diagnostic metadata only. No victim ranking, promotion policy, capacity accounting by bytes, or automatic placement is implemented. Each expert record's fixed byte size is tracked, but aggregate VRAM/RAM budgets belong to a future resource manager.

## Validation and limits

`make test-expert-residency` checks duplicate/capacity handling, invalid tier/device pairs, load/move/eviction success and failure, failed-load retry, metadata snapshots and diagnostic output, bounded unique leases, in-flight transition protection, GPU device ID zero, and concurrent acquire/release callers. Baseline x86-64/no-AVX, ASan/UBSan and ThreadSanitizer checks pass.

This is a host-only state machine. It allocates only registry metadata. It does not load, transfer, retain or free expert weights, select an eviction victim, parse model metadata, connect to MoE routing, or claim Qwen4/Inkling runtime support. P3.11–P3.16 require a validated model/runtime route and backend ownership before they can make execution claims.

See the [P3 checklist](../tasks/phase-3-shared-memory-expert-residency.md#checklist), [heterogeneous-memory design](../research/2026-12-03-heterogeneous-memory-residency.md#41-expert-residency), [API](../../shared/expert_residency.h), [implementation](../../shared/expert_residency.c), and [test](../../01-qwen3-inference/test_expert_residency.c).
