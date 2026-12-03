# Architecture decision log

This is the durable record of decisions and current proposals. Task status lives in docs/tasks/; evidence and rationale are linked here.

## D-001 — Preserve current repository; add direct upstream source

**Date:** 2026-12-03  
**Status:** accepted for P0  
**Decision:** keep aliasfoxkde/llm.asm as the working repository; treat alesha-pro/llm.asm as architectural upstream and ryasrk/llm.asm as selected PTX source. Add remotes and pin commits before porting.  
**Rationale:** retain current code, branches and planning history while restoring direct visibility into upstream. A remote does not change GitHub's fork-parent relationship.  
**Validation:** P0.1–P0.3.  
**References:** [lineage and porting strategy](../research/2026-12-03-heterogeneous-memory-residency.md#3-repository-lineage-and-source-strategy).

## D-002 — Maintain distinct CPU ISA and GPU architecture tiers

**Date:** 2026-12-03  
**Status:** accepted  
**Decision:** safe x86-64 baseline + runtime CPU dispatch; independent GPU kernel paths selected by CC. The i5 AVX2 / RTX CC12.0 path and X5675 SSE4.2 / V100 CC7.0 path must be independently validated.  
**Rationale:** a single AVX2/CC8+ implementation cannot be assumed to run on X5675/Volta.  
**Validation:** P0 inventory, P1 dispatch tests, P2 per-architecture tests.  
**References:** [hardware matrix](../research/2026-12-03-heterogeneous-memory-residency.md#2-target-hardware-matrix).

## D-003 — Use explicit heterogeneous memory tiers

**Date:** 2026-12-03  
**Status:** accepted as architecture  
**Decision:** treat CPU RAM, each GPU VRAM and NVMe as separate memory tiers behind a logical residency manager. Do not claim a uniform shared memory pool.  
**Rationale:** ownership, bandwidth, latency, mapping and transfer costs differ by tier/device.  
**Validation:** P3.1–P3.16 and benchmark gates.  
**References:** [memory and expert architecture](../research/2026-12-03-heterogeneous-memory-residency.md#4-memory-model-and-expert-execution).

## D-004 — CPU dispatch does not require copying VRAM-resident expert weights

**Date:** 2026-12-03  
**Status:** accepted as execution model  
**Decision:** CPU may prepare and dispatch GPU work using an expert already resident in that GPU's VRAM; the GPU performs the matrix operations. A CPU worker computing the expert itself needs host-accessible weights.  
**Rationale:** distinguish orchestration from compute ownership.  
**Validation:** P3.10–P3.14 through transfer telemetry and parity.  
**References:** [expert residency](../research/2026-12-03-heterogeneous-memory-residency.md#41-expert-residency).

## D-005 — Canonical host backing for immutable lookup tables

**Date:** 2026-12-03  
**Status:** accepted as architecture; access strategy benchmark-dependent  
**Decision:** use one canonical read-only host backing where suitable; map/register bounded regions or gather/stage requested rows, with per-GPU mappings and optional VRAM caches.  
**Rationale:** avoid full per-GPU table duplication while making PCIe/remote-read costs explicit.  
**Validation:** P3.2–P3.9 on actual PLE/Engram workload.  
**References:** [shared table design](../research/2026-12-03-heterogeneous-memory-residency.md#42-shared-host-resident-n-gram--ple-table).

## D-006 — Atomic task files are the source of task status

**Date:** 2026-12-03  
**Status:** accepted  
**Decision:** task execution lives in phase-specific checklists. TASKS.md indexes them; ROADMAP.md summarizes.  
**Rationale:** avoid duplicating mutable status across several large planning documents.  
**Validation:** documentation-maintenance checks and task updates.

## D-007 — Separate project knowledge stores by purpose

**Date:** 2026-12-03  
**Status:** accepted  
**Decision:** instructions, tasks, research, planning, history, memory, knowledge, features, skills and tools each have separate ownership and a short folder index.  
**Rationale:** improve human navigation, agent retrieval and context management without copying whole documents between folders.  
**Validation:** each folder's README, link validation and docs maintenance skill.

## D-008 — Store long reusable instructions in the repository

**Date:** 2026-12-03  
**Status:** accepted  
**Decision:** docs/instructions/AGENT.md is the canonical long-form agent prompt; root AGENTS.md is the bootstrap. Individual handoffs should be concise references to a task ID and these documents.  
**Rationale:** durable instructions survive chat/session changes and remain reviewable.  
**Validation:** confirm supported coding-agent clients read root AGENTS.md; add adapters only as needed.

## D-009 — Record AI work as evidence-oriented activity, not transcripts

**Date:** 2026-12-03  
**Status:** accepted  
**Decision:** substantive AI runs record task IDs, known agent identity, skills actually used, tools/commands actually invoked, changed files, tests, evidence and commits. Do not record hidden deliberation or raw irrelevant transcripts.  
**Rationale:** auditable engineering and reproducible work without storing private reasoning traces.  
**Validation:** use [work-log template](../history/work-log-template.md) for next substantive agent run.
