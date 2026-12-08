# P3.10a — Expert residency promotion/move audit correction

**Date:** 2026-12-08 UTC  
**Status:** move-state correction implemented in `16aead0` and validated; P3.13 can build on explicit residency transitions.

While reviewing the P3.13 cold-stage/promotion contract against P3.10, an API gap appeared: a READY expert could not move from host RAM to GPU VRAM or between GPU devices. The prior manager only represented cold-to-resident load and resident-to-cold eviction.

Added an explicit `MOVING` state with target tier/device visible in snapshots. Begin-move requires READY state and zero in-flight leases; acquisition is rejected while moving. Success publishes the target location. Failure restores READY with the prior tier/device unchanged. Tests cover a rejected same-location move, blocked moves with a live lease, acquire rejection while moving, failure rollback, host promotion, and GPU ordinal 0 promotion.

`make test-expert-residency` passed with the no-AVX audit. ASan/UBSan, ThreadSanitizer and 100 repeated runs passed. No GPU was used; these are metadata transition tests only.

The registry still does not own or move weights. The caller must perform and clean up transfers, then report success/failure. See the [P3.10 design](../planning/2026-12-08-expert-residency-metadata.md), [API](../../shared/expert_residency.h), [implementation](../../shared/expert_residency.c), [Phase 3 checklist](../tasks/phase-3-shared-memory-expert-residency.md#checklist), and [validation evidence](evidence/2026-12-08-p3-10a-resident-move-audit/).
