# P3.8 — Per-device hot-row cache contract

**Status:** backend-neutral host-side cache manager and fake-backend tests complete; actual CUDA residency and runtime use remain open.

## Cache identity and row lifecycle

Each cache instance belongs to one device ID and stores a fixed number of fixed-size rows. Identity is the full `(key, version)` pair; hash-bucket collisions are resolved by comparing both values. A miss selects an invalid slot or an unleased victim, invalidates the old backend slot, uploads the new row, and publishes metadata only after upload succeeds. Initialization also sets a fixed active-lease capacity. Each successful acquisition receives a unique active lease ID, so releasing a copied, already released lease cannot consume a sibling caller's reference. A generation tag prevents stale lease release after slot reuse.

`hot_row_cache_backend` is deliberately narrow: upload the complete row to a device slot and invalidate a slot. The current fake backend tests this boundary; no CUDA cache backend or inference call site exists. The callback must finish the row upload before returning and executes while the cache's small atomic lock is held. A production backend must keep the callback bounded or move to an explicit pending-transfer state before connecting asynchronous H2D.

## Replacement and telemetry

The caller selects LRU or LFU at initialization. The module does not select a default, decay frequencies, or enable a cache policy in inference. A miss is counted whenever the full key/version lookup fails, even if capacity, invalidation or upload then prevents acquisition. It separately records hits, misses, evictions, uploads, upload/invalidation failures, resident rows, active-lease capacity and in-flight references. Exhausting the bounded lease table returns busy without creating an acquisition. P3.9 must compare policies and sizes against representative model-derived traces; the current implementation is a correctness primitive, not an optimization result.

Hash lookup is expected O(1); victim selection scans all slots and is O(capacity). The current design is appropriate for a bounded hot set. If measured capacities make victim selection material, P3.9 may justify a policy-specific heap or clock structure while keeping the API stable.

## Follow-up requirements

- Add a CUDA backend with explicit device allocation ownership and test row upload, key-to-slot lookup, replacement, and invalidation on each supported device.
- Integrate query lookup and slot leases with the Qwen4 PLE and the P3.7 transfer completion fence. The current repository has no Qwen4 inference runtime to accept this integration.
- Add cancellation, device loss, failed upload, invalidation retry, key-version rollover and backpressure tests at the actual runtime boundary.
- Use P3.6b/P3.9 model-derived traces to compare hit rate and end-to-end result; keep policies opt-in until a repeated matched workload win is shown.

See the [P3.8 checklist](../tasks/phase-3-shared-memory-expert-residency.md#checklist), [API](../../shared/hot_row_cache.h), [implementation](../../shared/hot_row_cache.c) and [test report](../history/2026-12-08-p3-8a-hot-row-cache-contract.md).
