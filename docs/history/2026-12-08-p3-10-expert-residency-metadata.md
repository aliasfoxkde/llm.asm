# P3.10 — Expert residency metadata state machine

**Date:** 2026-12-08 UTC  
**Status:** acceptance met in `203a0d0` for the standalone metadata contract; P3.11–P3.16 remain open.

Added `shared/expert_residency.{h,c}` with bounded expert and lease capacities. The registry tracks `(model_id, layer_index, expert_index)`, byte size, opaque quantization/type ID, caller-defined eviction priority, generation, cold/host/GPU tier, target placement, state and in-flight references. Load and eviction transitions are explicit and recover from reported failures. Unique lease IDs prevent copied releases from consuming a sibling reference. GPU device ordinal/ID zero is valid because placement tier carries the distinction.

The test covers duplicate and capacity behavior, invalid tiers, GPU ID zero, COLD→LOADING→READY, failed-load retry, lease-capacity exhaustion, copied-token rejection, in-flight eviction refusal, eviction recovery, snapshot diagnostics, and concurrent acquisition/release. The diagnostic includes expert identity, state, tier, device, bytes, type ID, priority and live reference count.

`make test-expert-residency` passed with the baseline x86-64/no-AVX audit. ASan/UBSan, ThreadSanitizer and 100 repeated runs passed. `make test-hot-row-cache` also passed after the adjacent P3.8a.1 lease audit correction. No GPU was used.

This module tracks metadata only. It does not allocate, transfer or free weights; parse GGUF; account aggregate tier budgets; rank eviction candidates; connect to routing; or establish Qwen4/Inkling inference support. See the [design](../planning/2026-12-08-expert-residency-metadata.md), [API](../../shared/expert_residency.h), [implementation](../../shared/expert_residency.c), [Phase 3 checklist](../tasks/phase-3-shared-memory-expert-residency.md#checklist), and [raw validation](evidence/2026-12-08-p3-10-expert-residency-metadata/).
