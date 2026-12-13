# P8 — Engineering quality, regression automation and maintainability

**Purpose:** remove preventable integration friction and enforce repeatable validation without destabilizing the current Phase 1 scope. Start only after the post-current-scope handoff gate. Keep each change independently reviewable.

## Inventory and automated protection

- [x] **P8.1 — Reconcile authoritative project status at the handoff checkpoint.** Fetch the live implementation head and Phase 1 checklist; reconcile `docs/TASKS.md`, `docs/ROADMAP.md`, `docs/memory/current-state.md` and handoff notes. **Acceptance:** summaries identify the exact live commit and current open/blocked task; no summary claims a status inconsistent with its source checklist. **Done 2026-12-12:** live head `c9b8cbe` on `stable` (1125 commits ahead of `main`, strict ancestor). Reconciled the phase-7 benchmark checklist from blanket "todo" to true state (planning complete; P7.4–P7.6/P7.9/P7.12 implemented, 68 tests pass; product layers todo); corrected the stale active-branch reference in `current-state.md`; updated `TASKS.md` future-product section. Evidence: [current-state P8.1 note](../memory/current-state.md), [phase-7 register](phase-7-benchmark-product-platform.md).
- [x] **P8.2 — Inventory and classify all build/test/benchmark targets.** Produce a machine-readable or tabular target map covering source build, unit/oracle, model-backed, integration, docs, hardware-only, quality and performance classes. Record dependencies, host requirements and side effects. **Acceptance:** every public Make target is classified and device-affecting commands are explicitly gated. **Done 2026-12-12:** `scripts/inventory_make_targets.py` parses the Makefile and classifies all 396 public rule targets into the P8.2 classes; generated [make-target-inventory.md](../tools/make-target-inventory.md) + [JSON](../tools/make-target-inventory.json); 24 device-affecting targets flagged with gating (GPU lock, CUDA pinning, nvidia-smi, SSH); empty `CUDA_VISIBLE_DEVICES=` correctly treated as CPU-only. Verified by `make make-target-inventory` (14 unit tests + `--check` staleness gate).
- [x] **P8.3 — Define one deterministic hardware-free CPU regression target.** Compose existing safe-dispatch, quantization, operator/oracle, bounds/alias/failure and documentation checks into one documented command. **Acceptance:** it runs without model downloads, GPU context, SSH or privileged host changes and emits nonzero status on failure. **Done 2026-12-12:** `make cpu-regression` composes inventory `--check`, safe-dispatch gate, CPU feature/gate checks, math/safe-math oracles, Q4/Q8 scalar+threadpool kernels, Q4 dequant, tensor metadata, bounded-search bounds and docs-check. Verified on the CPU-only host: exit 0 on success, exit 2 on a stale-inventory failure. Also fixed 4 pre-existing docs-check failures (added `docs/architecture|contracts|handoff/README.md` indexes; linked `tasks/phase-7-inkling-runtime-integration.md` in TASKS.md) so the target is green.
- [ ] **P8.4 — Add CI coverage for the deterministic CPU regression target.** Run it on pull requests and relevant implementation branches; upload concise logs/manifests. **Acceptance:** a clean hosted runner executes it from a fresh checkout; hardware-only work is skipped explicitly and cannot silently pass as tested.
- [ ] **P8.5 — Establish test tiers and fixture policy.** Define fast unit/oracle, model-backed CPU slice, end-to-end CPU, hardware GPU and long quality/performance tiers with explicit fixture hashes and run costs. **Acceptance:** every major test target maps to one tier and the default PR lane remains bounded and deterministic.
- [ ] **P8.6 — Add a validation manifest schema and common runner.** Reuse evidence conventions for command, commit, model/source hashes, host, compiler/toolchain, limits, raw artifact paths and result status. **Acceptance:** representative operator and model-backed tests emit schema-valid manifests without duplicated metadata code.

## Build and test maintainability

- [ ] **P8.7 — Modularize Makefile orchestration without changing public targets.** After P8.2, split coherent source/build, CPU test, GPU, bare-metal, trainer, docs, benchmark and capture concerns into included make fragments or small scripts. **Acceptance:** documented Make targets and outputs remain compatible; clean builds and regression targets match before/after.
- [ ] **P8.8 — Consolidate repeated capture/oracle helper logic.** Identify duplicated artifact readers, capture parsing, tensor-range checks, numerical comparisons and manifest writers. Extract shared helpers while leaving thin per-task front ends and archived evidence intact. **Acceptance:** representative legacy and new validation scripts pass with shared helpers; no evidence or fixtures are deleted.
- [ ] **P8.9 — Add a single discoverable target catalog.** Publish target name, purpose, class, required hardware, expected runtime and destructive side effects. **Acceptance:** docs are generated or checked from the same inventory as Make targets, avoiding a second manually maintained registry.

## Runtime and API hardening

- [ ] **P8.10 — Remove avoidable scratch allocation from hot operator calls.** Introduce caller/runtime-owned workspaces for selected operators such as state mixing; retain simple reference APIs for tests. **Acceptance:** parity and failure-atomic/alias/overflow tests pass; integrated allocation counts and latency are measured.
- [ ] **P8.11 — Define immutable model artifact and mapped-view integrity.** Specify whether runtime requires content-addressed immutable files, snapshots or revalidation; prove mapping remains valid for the full lifetime. **Acceptance:** tests detect/reject backing-file mutation or document and enforce a stronger immutable-storage contract.
- [ ] **P8.12 — Audit tensor and route API bounds/complexity.** Review public C/NASM boundaries for byte-size overflow, caller buffer capacities, aliasing, partial-write behavior and algorithmic scaling; prioritize route-scatter duplicate detection. **Acceptance:** adversarial boundary tests and representative scale benchmarks pass; accepted limitations are documented.
- [ ] **P8.13 — Enforce branch protection and required checks.** Configure `main` protection, required PR checks and review/promotion policy. **Acceptance:** a test PR cannot merge without required checks; document repository-admin actions that cannot be automated from this branch.

## Exit criteria

P8 is complete when the normal CPU PR path executes deterministic regression checks; test tiers and evidence manifests are reusable; build targets remain backward-compatible but modular; runtime hot-path ownership and integrity are explicit; and mainline promotion is protected by required checks.

## References

- [Implementation quality audit](../audits/2026-12-07-implementation-quality-audit.md)
- [Post-current-scope integration plan](../planning/2026-12-07-post-current-scope-runtime-integration-and-quality-plan.md)
- [Engineering practices](../PRACTICES.md)
- [Benchmark protocol](../benchmarks/README.md)
