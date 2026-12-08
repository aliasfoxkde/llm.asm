# P3.13 — Cold expert staging and promotion

**Status:** design split only; no expert weight loader or backend added yet.

## Delivery slices

1. **P3.13a — bounded cold-file to host staging.** Use caller-supplied immutable source backing and checked `(offset, byte_count)` ranges. The host cache must have explicit slot and total-byte ceilings, report used/peak bytes, preserve exact source bytes, and return all reservations on allocation/copy failure. A lease prevents eviction while CPU code reads the staged bytes. Eviction frees owned host storage only after leases drain. Initial tests use synthetic files plus malformed/truncated ranges; a model-derived tensor source is required before any model support claim.
2. **P3.13b — host-to-GPU1 promotion.** Under `/home/mkinney/LLM/.gpu.lock`, expose only V100 GPU1 by UUID and use bounded device allocation/copy. Keep the host copy and lease until a completion fence proves the device copy is complete. On failure, leave the host tier valid and release partial device state. Verify exact bytes and post-run cleanup; this is a functional smoke, not a performance result. P0.7 still prohibits sustained/dual-GPU stress.
3. **P3.13c — model/runtime binding.** Bind validated expert/component identities and actual source ranges to a real model route only after a Qwen4 or Inkling inference call site exists. This remains blocked by the current runtime seam audit.

## Ownership boundary

The P3.10 registry tracks one primary placement and in-flight use but does not own memory. The staging backend owns host/device allocations and must coordinate each successful tier transition with it. A move is committed only after the target allocation/copy is complete; rollback must leave the old source allocation intact. If the backend keeps replicas, the metadata contract must be extended to represent them before integration rather than treating one copy as absent.

## Acceptance boundary

P3.13a can pass independently with a deterministic fake allocator and bounded host buffers. P3.13b needs a bounded UUID-pinned GPU1 test. P3.13c and any throughput/quality claim require the real model runtime, component-aware metadata and end-to-end parity. No automatic placement policy is enabled by these primitives.

See the [Phase 3 task](../tasks/phase-3-shared-memory-expert-residency.md#checklist), [P3.10 metadata design](2026-12-08-expert-residency-metadata.md), [P3.4 staging pool](2026-12-08-pinned-staging-pool.md), and [runtime gate audit](../history/2026-12-08-p3-runtime-gate-audit.md).
