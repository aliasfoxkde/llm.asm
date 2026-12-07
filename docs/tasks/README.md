# Atomic task lists

Each phase file is authoritative for task status, prerequisites, evidence and acceptance criteria. [../TASKS.md](../TASKS.md) indexes tasks; [../ROADMAP.md](../ROADMAP.md) summarizes strategy.

## Cross-cutting governance

- [Documentation and AI-agent governance](documentation-ai-governance.md) — validate docs, agent instructions, repository skills, host tools, automated checks and evidence-oriented AI records. Can proceed alongside P0.

## Core implementation phases

- [P0 — Source, hardware, model and baseline inventory](phase-0-source-hardware-model-baseline.md)
- [P1 — CPU portability, dispatch and quantization](phase-1-cpu-dispatch-quantization.md)
- [P2 — GPU architecture compatibility and multi-GPU](phase-2-gpu-architecture-multigpu.md)
- [P3 — Shared memory, table staging and expert residency](phase-3-shared-memory-expert-residency.md)
- [P4 — Autotuning and persistent profiles](phase-4-autotuning-profiles.md)
- [P5 — Configuration and UX](phase-5-configuration-ux.md)

## Future and stretch phases

- [P6 — ARM64, Android and low-power mobile/edge inference](phase-6-arm64-android-mobile.md) — downstream future phase; feasibility first, implementation only after a go/no-go review.

P6 does not gate P0–P5. Keep it visible as a deliberate expansion target without fragmenting the current delivery sequence.

## Queued post-current-scope phases

- [P7 — Inkling CPU runtime integration and end-to-end validation](phase-7-inkling-runtime-integration.md) — queued behind the current owner-authorized Phase 1 scope.
- [P8 — Engineering quality, regression automation and maintainability](phase-8-engineering-quality-ci.md) — queued follow-on; preserve current Phase 1 work.

P7/P8 must not interrupt the active Phase 1 scope. Begin only after the project owner closes or explicitly checkpoints that scope and the handoff gate passes.

## Checklist format

Every task has a stable ID, status, prerequisite, single primary action, expected artifact and explicit acceptance criteria. Check an item only after evidence is linked. Record commit/PR and concise completion notes. If blocked, record the blocker and unblock condition.
