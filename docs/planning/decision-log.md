# Architecture decision log

This is the durable record of decisions and current proposals. Task status lives in docs/tasks/; evidence and rationale are linked here.

## D-001 — Preserve current repository; add direct upstream source

**Date:** 2026-12-03
**Status:** accepted for P0
**Decision:** keep aliasfoxkde/llm.asm as working repository; treat alesha-pro/llm.asm as architectural upstream and ryasrk/llm.asm as selected PTX source. Add remotes and pin commits before porting.
**Rationale:** retain current code, branches and planning history while restoring direct upstream visibility. A remote does not change GitHub fork-parent metadata.
**Validation:** P0.1–P0.3.
**References:** [lineage and porting strategy](../research/2026-12-03-heterogeneous-memory-residency.md#3-repository-lineage-and-source-strategy).

## D-002 — Maintain distinct CPU ISA and GPU architecture tiers

**Date:** 2026-12-03
**Status:** accepted
**Decision:** safe x86-64 baseline + runtime CPU dispatch; independent GPU kernel paths selected by compute capability. i5 AVX2/RTX CC12.0 and X5675 SSE4.2/V100 CC7.0 must be independently validated.
**Rationale:** one AVX2/CC8+ implementation cannot be assumed to run on X5675/Volta.
**Validation:** P0 inventory, P1 dispatch tests, P2 per-architecture tests.
**References:** [hardware matrix](../research/2026-12-03-heterogeneous-memory-residency.md#2-target-hardware-matrix).

## D-003 — Use explicit heterogeneous memory tiers

**Date:** 2026-12-03
**Status:** accepted as architecture
**Decision:** treat CPU RAM, each GPU VRAM and NVMe as separate memory tiers behind a logical residency manager. Do not claim a uniform shared pool.
**Rationale:** ownership, bandwidth, latency, mapping and transfer costs differ.
**Validation:** P3.1–P3.16 and benchmark gates.
**References:** [memory and expert architecture](../research/2026-12-03-heterogeneous-memory-residency.md#4-memory-model-and-expert-execution).

## D-004 — CPU dispatch does not require copying VRAM-resident expert weights

**Date:** 2026-12-03
**Status:** accepted as execution model
**Decision:** CPU may prepare and dispatch GPU work using an expert already resident in VRAM; GPU performs matrix operations. CPU execution requires host-accessible weights.
**Rationale:** distinguish orchestration from compute ownership.
**Validation:** P3.10–P3.14 through transfer telemetry and parity.
**References:** [expert residency](../research/2026-12-03-heterogeneous-memory-residency.md#41-expert-residency).

## D-005 — Canonical host backing for immutable lookup tables

**Date:** 2026-12-03
**Status:** accepted as architecture; access strategy benchmark-dependent
**Decision:** use canonical read-only host backing where suitable; map/register bounded regions or gather/stage rows, with per-GPU mappings and optional VRAM caches.
**Rationale:** avoid per-GPU table duplication while exposing interconnect costs.
**Validation:** P3.2–P3.9 on actual PLE/Engram workload.
**References:** [shared table design](../research/2026-12-03-heterogeneous-memory-residency.md#42-shared-host-resident-n-gram--ple-table).

## D-006 — Atomic task files are the source of task status

**Date:** 2026-12-03
**Status:** accepted
**Decision:** task execution lives in phase checklists. TASKS.md indexes them; ROADMAP.md summarizes.
**Rationale:** avoid competing mutable status trackers.
**Validation:** docs maintenance checks.

## D-007 — Separate project knowledge stores by purpose

**Date:** 2026-12-03
**Status:** accepted
**Decision:** instructions, tasks, research, planning, history, memory, knowledge, features, skills and tools have separate ownership and short folder indexes.
**Rationale:** improve navigation and context management without duplication.
**Validation:** folder READMEs and link validation.

## D-008 — Store long reusable instructions in the repository

**Date:** 2026-12-03
**Status:** accepted
**Decision:** docs/instructions/AGENT.md is canonical long-form agent prompt; root AGENTS.md is bootstrap. Handoffs should reference task IDs and canonical docs.
**Rationale:** durable, reviewable instructions.
**Validation:** confirm supported clients read root AGENTS.md.

## D-009 — Record AI work as evidence-oriented activity, not transcripts

**Date:** 2026-12-03
**Status:** accepted
**Decision:** substantive AI runs record task IDs, agent identity when known, skills actually used, tools/commands invoked, changed files, tests, evidence and commits. Do not record hidden deliberation.
**Rationale:** auditable engineering without private reasoning traces.
**Validation:** use [work-log template](../history/work-log-template.md).

## D-010 — Keep ARM/mobile as a portable downstream backend workstream

**Date:** 2026-12-04
**Status:** accepted future direction; implementation deferred
**Decision:** define backend boundaries so AArch64 can be added without rewriting model loading, tokenization, scheduling or serving. Linux ARM64 CPU is the first portability target; Android NDK, Adreno Vulkan and Qualcomm QNN/Hexagon are separate optional backends. Phone-hosted inference is a stretch goal, not a core milestone requirement.
**Rationale:** ARM offers low-power edge capacity, but SoC accelerators, Android lifecycle, thermals and model support vary by device. Avoid coupling the portable core to one vendor runtime.
**Validation:** P6.1–P6.14; exact handset and SDK support must be verified before claims.
**References:** [ARM64/Android research](../research/2026-12-04-arm64-android-mobile.md), [P6 checklist](../tasks/phase-6-arm64-android-mobile.md).

## D-011 — Add versioned per-tensor metadata without changing legacy Q8 files

**Date:** 2026-12-04
**Status:** accepted for P1 delivery
**Decision:** preserve `.asmbin` v1/v2 bytes and default exports. Add opt-in v3 with a 32-byte header extension pointing to an appended, aligned descriptor table. Each 40-byte descriptor identifies a tensor and layer, storage dtype/layout, rank/dimensions, absolute offset and payload length. The v3 runtime validates the complete Q8/F32 inventory and exact existing payload offsets. It rejects Q4_0 payload files until inference integration supports them; the exporter can emit selected Q4_0 tensors for format tests only.
**Rationale:** adding Q4_0 bytes without per-tensor type and stride metadata would make the existing global-Q8 pointer arithmetic unsafe. A versioned format gives later kernels enough information while keeping old model artifacts readable.
**Validation:** P1.9 exports and loads v1/v2/v3 Q8 fixtures; Q4_0 descriptor round trip passes and the runtime rejects the Q4_0 fixture; malformed v3 descriptors are rejected.
**References:** [P1.9 implementation record](../history/2026-12-04-p1-9-metadata-progress.md), [P1 checklist](../tasks/phase-1-cpu-dispatch-quantization.md).

## D-012 — Isolate Inkling CPU execution from the Qwen3 runtime

**Date:** 2026-12-05
**Status:** accepted design; implementation awaits staged oracles
**Decision:** add Inkling as a separate model-contract, tensor-view, graph/state and CPU-operator path over validated GGUF inputs. Preserve the current Qwen3 `.asmbin` loader and forward path. Do not use `.asmbin` v3's fixed Qwen3 descriptor topology to imply Inkling support.
**Rationale:** P1.139 found no integrated Inkling runtime despite the completed metadata, tokenizer, decoder, state-reference and adapter-export evidence. Inkling2Loop's repeated visits and per-pass state are model semantics; a converter or isolated kernel cannot establish end-to-end correctness.
**Validation:** the staged oracle and release gates are specified in [P1.140 runtime boundary](2026-12-05-inkling-cpu-runtime-boundary.md); the first runtime claim requires complete base next-token top-logit parity, followed separately by adapter parity.
**Constraints:** no speculative optimized kernels, GPU/Volta stress, or hybrid scheduling before their independent prerequisites pass.

## D-013 — Prioritize Qwen4-35B-A3B as the primary future workload

**Date:** 2026-12-05
**Status:** accepted target preference; implementation and comparative claims remain unvalidated
**Decision:** use Qwen4-35B-A3B as the primary candidate for future support and matched workload benchmarking, as requested by the user. Keep Qwen3 as the current validated `llm.asm` CPU baseline and retain Inkling's pinned CPU references and task evidence. Do not remove the existing Inkling workstream or mark Qwen4 supported until full model, quality and performance gates pass.
**Rationale:** the user intends to use Qwen4 for Infra and has staged Qwen4 artifacts and preliminary T5500 results. Qwen4 is a different architecture from the current Qwen3 assembler path; local artifacts include hybrid attention, PLE/Engram and MTP assets. The assertion that it beats Inkling across every quality and speed metric is a hypothesis requiring matched tests.
**Validation:** P0.19a inventory only; P0.19b and architecture-specific implementation remain open.
**References:** [Qwen4 readiness research](../research/2026-12-05-qwen4-model-target.md), [T5500 inventory](../history/evidence/2026-12-05-qwen4-t5500-audit.json), [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## D-014 — Direct mmap GGUF over normalized internal container

**Date:** 2026-12-20
**Status:** accepted architecture; implementation awaits P2-06–P2-08
**Decision:** use direct mmap of GGUF files as the canonical model backing. Do not introduce a normalized internal container format. The runtime will mmap GGUF shards directly, validate tensor offsets/alignment/overlap at load time, and access tensor data through mapped pages. Large lookup tables (PLE/Engram) will use the same mmap backing with bounded pinned staging windows and per-GPU VRAM caches.
**Rationale:** GGUF is the target model format with existing tooling, validation and ecosystem support. Direct mmap avoids conversion overhead, preserves file integrity, enables lazy loading and page-cache sharing, and aligns with the heterogeneous memory architecture's canonical read-only backing model. A normalized container would add complexity, require a separate validation path, and duplicate storage without clear benefit. The existing GGUF parser (P2-03/04/05) already validates structure, offsets and alignment; the dequant reference (P2-06) and loader (P2-08) will operate on mmap'd GGUF data.
**Validation:** P2-06 dequant reference matches llama.cpp parity on mmap'd GGUF; P2-08 loader successfully loads and executes a model from mmap'd GGUF; P3.2–P3.9 table staging benchmarks show mmap backing meets latency/bandwidth requirements.
**Constraints:** no normalized container format; all model access through mmap'd GGUF; bounded pinned staging for GPU access; explicit tensor validation at load time.
**References:** [GGUF parser tests](../history/2026-12-20-p2-03-04-05-parser-validation.md), [heterogeneous memory architecture](../research/2026-12-03-heterogeneous-memory-residency.md#42-shared-host-resident-n-gram--ple-table), [CPU quant hybrid research](../research/2026-12-03-cpu-quant-hybrid.md#shared-n-gram--ple-table-across-cpu-and-multiple-gpus).
