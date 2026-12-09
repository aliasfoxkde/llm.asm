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

- [P6 — ARM64, Android and low-power mobile/edge inference](phase-6-arm64-android-mobile.md) — downstream feasibility-first phase.
- [P7 — Benchmark platform, public website and cross-platform application](phase-7-benchmark-product-platform.md) — public benchmark, marketing/docs site, CSR app and deployment architecture.
- The long-term bootable WebOS alignment is described in [the P7 plan](../planning/2026-12-09-benchmark-platform-product-plan.md). The ArtCraft-WebOS repository owns OS boot/install/system work; llm.asm is a possible local inference provider.

P6/P7 do not silently gate P0–P5. Keep future scope visible without fragmenting current delivery.

## Checklist format

Every task has a stable ID, status, prerequisite, single primary action, expected artifact and explicit acceptance criteria. Check an item only after evidence is linked. Record commit/PR and concise completion notes. If blocked, record the blocker and unblock condition.
