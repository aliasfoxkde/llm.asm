# P3.13 — Cold expert staging and promotion

**Status:** P3.13a bounded CPU staging and P3.13b bounded device promotion are implemented and validated; P3.13c runtime binding remains open.

## Delivery slices

1. **P3.13a — bounded cold-file to host staging. COMPLETE.** `shared/expert_host_staging.{h,c}` stages a checked source range into a bounded host store coupled to residency metadata. It exposes used/peak bytes, exact source copy, retry after allocation failure, unique tracked leases, lease-protected eviction and slot/byte backpressure. Synthetic source tests cover malformed/truncated ranges, size mismatch, capacity, retry, lease lifetime and concurrent acquire/release. See [P3.13a validation](../history/2026-12-08-p3-13a-host-staging.md). This is not GGUF parsing or model support.
2. **P3.13b — host-to-GPU1 promotion. COMPLETE as a bounded primitive.** P3.13b.1 passed a 4 KiB synthetic transfer under `/home/mkinney/LLM/.gpu.lock`, filtered and asserted the exact V100 GPU1 UUID, held the host lease through synchronous completion, matched all returned bytes, exercised the residency move and returned GPU1 to 0 MiB. P3.13b.2 adds a reusable bounded device allocation owner, unique device leases, retained host rollback replica, coordinated eviction, and fake-backend allocation/copy/fence failure tests. A final exact-UUID V100 smoke uses the reusable owner. This is functional validation only. P0.7 still prohibits sustained/dual-GPU stress.
3. **P3.13c — model/runtime binding.** Bind validated expert/component identities and actual source ranges to a real model route only after a Qwen4 or Inkling inference call site exists. This remains blocked by the current runtime seam audit.

## Ownership boundary

The P3.10 registry tracks one primary placement and in-flight use but does not own memory. The staging backend owns host/device allocations and must coordinate each successful tier transition with it. A move is committed only after the target allocation/copy is complete; rollback must leave the old source allocation intact. If the backend keeps replicas, the metadata contract must be extended to represent them before integration rather than treating one copy as absent.

## Acceptance boundary

P3.13a and P3.13b pass independently as bounded storage primitives. P3.13c and any throughput/quality claim require the real model runtime, component-aware metadata and end-to-end parity. No automatic placement policy is enabled by these primitives.

See the [Phase 3 task](../tasks/phase-3-shared-memory-expert-residency.md#checklist), [P3.10 metadata design](2026-12-08-expert-residency-metadata.md), [P3.4 staging pool](2026-12-08-pinned-staging-pool.md), and [runtime gate audit](../history/2026-12-08-p3-runtime-gate-audit.md).
