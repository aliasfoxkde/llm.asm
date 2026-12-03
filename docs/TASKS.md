# Task index

**Authority:** phase checklists in [tasks/](tasks/README.md) are the source of truth for atomic task status and acceptance evidence. This page is the navigation/index layer; [ROADMAP.md](ROADMAP.md) is the strategic overview.

## Current execution order

| Phase | Focus | Task list | Entry condition |
|---|---|---|---|
| DOC | Documentation and AI-agent governance validation | [DOC track](tasks/documentation-ai-governance.md) | Documentation structure is authored; validate it in actual clients/hosts |
| P0 | Source, hardware, model and baseline inventory | [Phase 0](tasks/phase-0-source-hardware-model-baseline.md) | Start here; no implementation prerequisites |
| P1 | CPU portability, runtime dispatch and quantization | [Phase 1](tasks/phase-1-cpu-dispatch-quantization.md) | P0 hardware/source/model baseline accepted |
| P2 | GPU architecture compatibility and multi-GPU | [Phase 2](tasks/phase-2-gpu-architecture-multigpu.md) | P0 accepted; physical T5500 safety gate passed before load testing |
| P3 | Shared host tables, expert residency and hybrid execution | [Phase 3](tasks/phase-3-shared-memory-expert-residency.md) | Relevant CPU/GPU paths independently validated |
| P4 | First-run discovery, autotuning and profile persistence | [Phase 4](tasks/phase-4-autotuning-profiles.md) | Stable measurements from supported backends |
| P5 | Configuration modes, CLI and dashboard | [Phase 5](tasks/phase-5-configuration-ux.md) | Config schema/runtime controls stable |

DOC can proceed alongside P0. It validates the documentation and AI-agent infrastructure; it does not gate initial source/hardware inspection.

## Authoritative references

- [Project overview and docs map](README.md)
- [Feature and support matrix](FEATURES.md)
- [Full implementation plan and design rationale](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Hardware and heterogeneous-memory architecture](research/2026-12-03-heterogeneous-memory-residency.md)
- [CPU quantization and hybrid research](research/2026-12-03-cpu-quant-hybrid.md)
- [Benchmark protocol](benchmarks/README.md)
- [Agent operating instructions](instructions/AGENT.md)
- [AI workflow and evidence requirements](instructions/AI-WORKFLOW.md)
- [Concise handoff template](instructions/handoff-template.md)
- [Skills catalogue and integration rules](skills/README.md)
- [Tools catalogue and discovery rules](tools/README.md)
- [Decision log](planning/decision-log.md)
- [Current project memory](memory/current-state.md)
- [Historical work ledger](history/README.md)
- [Validated knowledge and references](knowledge/README.md)

## Status model

Use exactly one status per task: `todo`, `doing`, `blocked`, `done`, or `dropped`.

- A task is **done** only when its acceptance criteria are met and evidence is linked.
- A task is **blocked** only with a concrete blocker, owner/action to unblock, and next review condition.
- A task is **doing** only while active work is underway. Unstarted work remains todo.
- Dropped tasks retain a rationale; do not silently delete them.
- Keep the phase checklist, this index, the roadmap summary and history consistent when a meaningful status change occurs.

## Task completion record

For every completed atomic task, record: task ID, date, commit/PR, implementation scope, commands/tests, relevant hardware and software, result, raw artifact/log location, quality result, and known limitations. A code commit alone is not evidence of correctness.

## Current priority

Start **P0.1 — Confirm repository state** and perform DOC.6–DOC.7 in the intended coding-agent client when available. Do not start speculative kernel or scheduler work until source lineage, both actual hardware inventories, physical safety constraints, model/adapter metadata and existing test baselines are recorded. See [P0 checklist](tasks/phase-0-source-hardware-model-baseline.md).
