# Upstream lineage and backend portability workstream

**Purpose:** make upstream evolution observable and evaluate selective algorithm and backend interoperability without destabilizing active CPU, GPU, runtime-integration or engineering-quality work.

This directory is intentionally self-contained. The active implementation agent and the queued Phase 7/8 work retain ownership of the existing runtime, global roadmap, task index, Makefile, shared operators and CI. Do not edit those surfaces from this workstream.

## Start here

| Document | Authority |
|---|---|
| [2026-12-08 lineage and portability audit](audits/2026-12-08-upstream-lineage-and-portability-audit.md) | Captured repository, branch and upstream state |
| [Algorithmic reference-project research](research/2026-12-08-algorithmic-reference-projects.md) | What to extract from Basalt, vLLM, llama.cpp, tinygrad and LiteRT |
| [Backend and architecture compatibility research](research/2026-12-08-backend-and-architecture-compatibility.md) | PTX versus SASS, device compatibility, model formats and integration boundaries |
| [Roadmap and implementation plan](planning/2026-12-08-upstream-lineage-and-backend-roadmap.md) | Milestones, architecture decision gates and long-range direction |
| [U1 upstream drift tooling](tasks/phase-u1-upstream-drift-tooling.md) | Read-only lineage and change-classification utility |
| [U2 backend compatibility](tasks/phase-u2-backend-compatibility-and-format-mapping.md) | Backend, device, driver, model and artifact compatibility matrix |
| [U3 selective-port readiness](tasks/phase-u3-selective-port-readiness.md) | Decision record and isolated portability proof |
| [U4 algorithmic systems research](tasks/phase-u4-algorithmic-systems-research.md) | Deep extraction of transferable algorithms and control logic |
| [Parallel-agent handoff](handoffs/2026-12-08-parallel-agent-handoff.md) | Copy/paste execution contract for the second agent |
| [Pinned source manifest](source-lock.json) | Exact source identities used for this audit |

## Scope boundary

This workstream owns only:
- reproducible source pinning, upstream history/diff analysis and lineage reporting;
- a read-only local Git audit utility and isolated tests for that utility;
- source-backed compatibility inventories for the fork PTX backend and upstream SASS/NVRM backend;
- algorithmic research on memory placement, scheduling, quantization, batching, speculative decoding, compiler search and accelerator delegation;
- model-container / weight-format compatibility analysis;
- provenance/licensing ledger and selective-port decision records.

It does **not** own:
- CPU quantization kernels, Inkling CPU operator validation or active P0/P1 work;
- current PTX kernel or host-runtime implementation, Volta execution or GPU route selection;
- GPU staging, row cache, expert residency, hybrid scheduling or autotuning implementation;
- Phase 7 Inkling inference runtime or Phase 8 CI/Makefile work;
- Qwen4, LFM2.5, Engram, DFlash2 or mobile runtime implementation;
- wholesale upstream merge, rebasing another agent's work or hardware testing.

## Source-of-truth and status rules

1. This directory's task files own U1/U2/U3/U4 task status until the work is integrated into the global task index.
2. Never mark a task done without exact source pins, commands, tests, artifacts and limitations.
3. Preserve the distinction between upstream claims, repository-recorded results and independently reproduced results.
4. Do not infer runtime support from a successful compile, parser, JIT load, instruction decode or isolated kernel.
5. Treat source snapshots as dated. Refresh the pins before a new port decision.
6. Do not alter global docs indexes while the active implementation and existing planning PRs are changing those same surfaces.

## Completion definition

The workstream is complete when an engineer can:
- identify the precise lineage and source revisions behind every imported subsystem;
- reproduce a local upstream drift report without mutating a worktree;
- understand the algorithmic choices in the reference engines and what could transfer to NASM/PTX;
- answer which device/backend/driver/model-format combinations are supported, experimental, incompatible or untested;
- make a documented keep/adapt/port/defer/reject decision for each candidate subsystem;
- establish a future port boundary without breaking the current PTX or CPU reference paths.

A full SASS backend port is **not** a success criterion for this planning/tooling branch. It requires a separate owner-approved implementation project after compatibility and safety gates pass.
