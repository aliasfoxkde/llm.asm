# P3.13b promotion lifecycle review and correction

**Review baseline:** `4a449d4` (`feat(memory): add bounded expert device promotion`).  
**Reviewed scope:** `shared/expert_device_promotion.{h,c}`, host-replica lifecycle, fake backend tests and exact-UUID CUDA smoke.  
**Disposition:** two confirmed findings corrected and retested before closing P3.13b.

## F-001 — Avoid holding the manager spin lock during backend transfers

- **Severity/confidence:** medium / high.
- **Location:** `expert_device_promoter_promote`, `expert_device_promoter_evict`.
- **Evidence:** the initial implementation held an atomic spin lock while calling device allocation, transfer, synchronization and release callbacks. A large synchronous copy could keep stats/acquire/eviction callers spinning for the entire transfer and burn CPU; operations on unrelated ready experts could not make progress.
- **Impact:** long transfers would add avoidable CPU contention and stall readers of already-resident experts.
- **Correction:** reserve a bounded slot and byte budget under the lock, mark it PROMOTING/EVICTING, then perform backend and residency work outside the lock. Reacquire only for short state/counter commits. The deterministic test blocks a backend copy and verifies stats return before the copy is released.
- **Acceptance:** `test_stats_progress_during_backend_copy` passes; TSan passes; fake callbacks may run concurrently and the public backend contract requires thread-safe callbacks.

## F-002 — Always fence an attempted copy before releasing its target

- **Severity/confidence:** high / high.
- **Location:** `expert_device_promoter_promote` copy/fence failure path.
- **Evidence:** short-circuit `copy_from_host(...) || synchronize(...)` skipped synchronization whenever the copy callback reported failure. A backend may report an enqueue/partial-copy error while work still references the destination, making immediate release unsafe.
- **Impact:** a pending DMA or backend operation could access freed destination memory.
- **Correction:** call `synchronize` after every attempted copy, even if `copy_from_host` reports failure. Document that the fence callback must guarantee destination quiescence even when it reports a synchronization error; allocation failure must leave no owned destination.
- **Acceptance:** fake copy failure asserts the fence callback still ran, all three injected failures preserve host-readable bytes and HOST_RAM metadata, and ASan/UBSan plus TSan pass. The actual Driver API smoke uses synchronous H2D plus context synchronization and exact D2H parity.

## Verification and limits

`make test-expert-device-promotion`, `make test-expert-host-staging`, `make test-expert-residency`, ASan/UBSan, TSan, 100 repeated fake-backend runs, and the no-AVX audit passed. The updated reusable owner passed a 4 KiB exact-UUID V100 GPU1 smoke under the exclusive lock and returned GPU1 to 0 MiB; GPU0's service allocation/process stayed unchanged. No performance test or inference/runtime binding was performed.

See [P3.13b validation](2026-12-08-p3-13b-device-promotion.md) and [evidence manifest](evidence/2026-12-08-p3-13b-device-promotion/manifest.json).
