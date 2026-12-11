# P3.8a — Per-device hot-row cache contract

**Date:** 2026-12-08 UTC
**Status:** CPU-managed per-device cache contract passes deterministic, sanitizer and concurrent-caller tests; P3.8 remains partial.

Added an opaque C cache manager with one cache instance per device ID, fixed slot/row capacity, full `(key, version)` identity, collision-safe hash chains, and generation-tagged in-flight leases. It tracks hits, misses, evictions, uploads, upload/invalidation failures, residents and active leases. The caller must select LRU or LFU; neither policy is enabled in inference. A slot with a live lease cannot be evicted. Failed invalidation preserves the old resident mapping. Failed upload leaves the new slot unpublished and can be retried.

The fake backend verifies row bytes, collision separation, version misses, LRU/LFU victim selection, busy-slot protection, stale-lease rejection, backend failure recovery, retryable destroy, statistics and eight concurrent same-key callers. Strict baseline x86-64 build and no-AVX audit pass. ASan/UBSan and ThreadSanitizer runs pass; 100 repeated deterministic contract runs pass.

This is a backend-neutral metadata and lease manager, not a GPU cache implementation. No real device row upload, PLE query integration, Qwen4 inference path, cache-size/hit-rate benchmark or policy selection is claimed. The callback currently completes upload synchronously while holding the cache lock. Actual CUDA residency and integration require P3.8b and an inference call site; P3.9 must compare replacement policies using model-derived traces.

See the [P3.8 cache plan](../planning/2026-12-08-hot-row-cache.md), [Phase 3 checklist](../tasks/phase-3-shared-memory-expert-residency.md) and [raw validation evidence](evidence/2026-12-08-p3-8a-hot-row-cache-contract/).
