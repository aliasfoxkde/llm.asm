# P3.13a — Bounded cold-source host staging

**Date:** 2026-12-08 UTC  
**Status:** implemented and validated; host-side primitive only.

Added a fixed-capacity host staging backend coupled to the P3.10 residency registry. Callers provide an immutable source mapping and checked byte range. The stager enforces slot and byte ceilings, performs an exact copy, reports used/peak capacity, and rolls back the reservation when allocation fails so the expert can be retried. Acquires create unique residency leases; eviction is rejected while any lease is active. Stager-owned residency lifecycle operations must use the stager API.

The deterministic test covers truncated/out-of-range input, descriptor-size mismatch, injected allocation failure and retry, byte-for-byte copy parity, slot/byte backpressure, copied-lease rejection, eviction protection, reuse, telemetry, and concurrent acquire/release. The allocator release callback is deliberately infallible because the API cannot safely recover ownership after an allocation has been released.

Validation: `make test-expert-host-staging`, `make test-expert-residency`, and the P3.1–P3.8a host regression targets passed. The staging binary passed the repository no-AVX audit, ASan/UBSan, ThreadSanitizer, and 100 repeated runs. Full details are in [validation evidence](evidence/2026-12-08-p3-13a-host-staging/validation.txt).

No GPU or model weights were used. This does not implement GGUF parsing, GPU1 promotion, runtime binding, inference, or a throughput claim. P3.13b remains a bounded GPU1 task gated by the GPU lock/P0.7 rules; P3.13c remains blocked on a real model runtime call site.

See the [implementation](../../shared/expert_host_staging.h), [source](../../shared/expert_host_staging.c), [test](../../01-qwen3-inference/test_expert_host_staging.c), [design split](../planning/2026-12-08-cold-expert-staging.md), and [Phase 3 checklist](../tasks/phase-3-shared-memory-expert-residency.md#checklist).
