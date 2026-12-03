# Atomic task lists

Each phase file is the authoritative checklist for task status, prerequisites, implementation steps, evidence and acceptance criteria. [../TASKS.md](../TASKS.md) indexes them; [../ROADMAP.md](../ROADMAP.md) summarizes strategy.

## Cross-cutting governance

- [Documentation and AI-agent governance](documentation-ai-governance.md) — verify docs architecture, root agent instructions, repository skills, actual host tool availability, automated docs checks and evidence-based AI work records. This track can proceed alongside P0.

## Implementation phases

- [P0 — Source, hardware, model and baseline inventory](phase-0-source-hardware-model-baseline.md)
- [P1 — CPU portability, dispatch and quantization](phase-1-cpu-dispatch-quantization.md)
- [P2 — GPU architecture compatibility and multi-GPU](phase-2-gpu-architecture-multigpu.md)
- [P3 — Shared memory, table staging and expert residency](phase-3-shared-memory-expert-residency.md)
- [P4 — Autotuning and persistent profiles](phase-4-autotuning-profiles.md)
- [P5 — Configuration and UX](phase-5-configuration-ux.md)

## Checklist format

Every task has a stable ID, status, prerequisite, single primary action, expected artifact and explicit acceptance criteria. Subtasks may use suffixes (for example P0.3a) when a parent task contains independently verifiable work.

A checklist item is checked only after its evidence is linked. Add a concise completion record and commit/PR reference. If blocked, record the blocker and unblock condition inline. Do not check a task merely because code was written.
