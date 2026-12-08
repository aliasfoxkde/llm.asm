# P3.8a.1 — Hot-row cache lease lifecycle audit correction

**Date:** 2026-12-08 UTC  
**Status:** lifecycle correction implemented and validated; P3.8 remains partial.

An audit found that the earlier cache's slot generation identified a resident row, not an individual acquisition. If two callers held the same row, a copied lease from caller A could be released twice and consume caller B's in-flight reference. A one-slot cache could then evict the row while B still used it.

The contract now accepts an explicit active-lease capacity, preallocates that bounded table, assigns a unique non-reused lease ID to each acquisition, and rejects copied or already released IDs. Exhausting the configured lease capacity returns `HOT_ROW_CACHE_BUSY` without issuing an acquisition. Stats report the configured capacity. The cache remains a host-side metadata contract with a synchronous fake backend; this change adds no CUDA residency or inference integration.

The regression acquires two leases for one row, copies and releases the first, confirms its copied token is rejected, confirms the second reference remains in flight and blocks eviction, then releases the second and verifies eviction can proceed. It also verifies the configured lease limit.

**Validation:** `make test-hot-row-cache` passed, including the baseline x86-64/no-AVX audit. ASan/UBSan passed. ThreadSanitizer passed. One hundred repeated deterministic test runs passed. `python3 scripts/test_check_docs.py` and `git diff --check` passed. No GPU was used.

See the [P3.8 cache contract](../planning/2026-12-08-hot-row-cache.md), [API](../../shared/hot_row_cache.h), [implementation](../../shared/hot_row_cache.c), [Phase 3 task](../tasks/phase-3-shared-memory-expert-residency.md#checklist), and [validation evidence](evidence/2026-12-08-p3-8a-lease-audit-correction/).
