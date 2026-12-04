# Task index

**Authority:** phase checklists in [tasks/](tasks/README.md) own atomic task status and acceptance evidence. This page is navigation; [ROADMAP.md](ROADMAP.md) is strategic overview.

## Current execution order

| Phase | Focus | Task list | Entry condition |
|---|---|---|---|
| DOC | Documentation and AI-agent governance validation | [DOC track](tasks/documentation-ai-governance.md) | Validate authored structure in actual clients/hosts |
| P0 | Source, hardware, model and baseline inventory | [Phase 0](tasks/phase-0-source-hardware-model-baseline.md) | Start here |
| P1 | CPU portability, runtime dispatch and quantization | [Phase 1](tasks/phase-1-cpu-dispatch-quantization.md) | Actual T5500 X5675 SAFE_CPU Qwen3 baseline, P1.6 dispatch coverage, and P1.11 scalar Q4_0 parity complete; P1.12 model integration remains |
| P2 | GPU architecture compatibility and multi-GPU | [Phase 2](tasks/phase-2-gpu-architecture-multigpu.md) | P0 accepted; T5500 safety gate before load tests |
| P3 | Shared host tables, expert residency and hybrid execution | [Phase 3](tasks/phase-3-shared-memory-expert-residency.md) | CPU/GPU paths independently validated |
| P4 | Discovery, autotuning and profile persistence | [Phase 4](tasks/phase-4-autotuning-profiles.md) | Stable backend measurements |
| P5 | Configuration modes, CLI and dashboard | [Phase 5](tasks/phase-5-configuration-ux.md) | Runtime controls stable |
| P6 | ARM64, Android and low-power edge inference (future/stretch) | [Phase 6](tasks/phase-6-arm64-android-mobile.md) | P0–P5 stable; explicit go/no-go |

DOC can proceed alongside P0. P6 is downstream, not a prerequisite for the current x86/NVIDIA workstream. Feasibility research may be refined earlier, but implementation must not displace P0–P5 without explicit reprioritization.

## Authoritative references

- [Project overview and docs map](README.md)
- [Feature and support matrix](FEATURES.md)
- [Full implementation plan](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Hardware and heterogeneous-memory architecture](research/2026-12-03-heterogeneous-memory-residency.md)
- [ARM64 and Android feasibility](research/2026-12-04-arm64-android-mobile.md)
- [CPU quantization and hybrid research](research/2026-12-03-cpu-quant-hybrid.md)
- [Benchmark protocol](benchmarks/README.md)
- [Agent instructions](instructions/AGENT.md)
- [AI workflow](instructions/AI-WORKFLOW.md)
- [Handoff template](instructions/handoff-template.md)
- [Skills](skills/README.md) · [Tools](tools/README.md)
- [Decision log](planning/decision-log.md)
- [Current project memory](memory/current-state.md)
- [History](history/README.md)
- [Validated knowledge](knowledge/README.md)

## Status model

Use exactly one status per task: todo, doing, blocked, done, or dropped. Done requires acceptance evidence; blocked requires a concrete blocker and unblock condition; unstarted work remains todo. Dropped tasks retain rationale. Keep phase checklist, index, roadmap and history consistent.

## Task completion record

Record task ID, date, commit/PR, scope, commands/tests, hardware/software, results, raw artifacts, quality result and limitations. A code commit alone is not evidence of correctness.

## Current priority

P0.18 accepted the inventory with remaining hardware/runtime gaps explicitly blocked. P0.11 established pinned Qwen3 CPU baselines on Fedora AVX2 and T5500 SAFE_CPU; Inkling runtime, an idle/locked RTX test window, and verified T5500 V100 physical integration remain blocked. P1.1–P1.4 established ISA gating and a provisional Fedora Q8 affinity/thread matrix under shared load; P1.7–P1.9 pinned Q4_0 rules, added the reference quantizer, and completed v3 tensor metadata with Q4_0 export/round-trip and safe runtime rejection; P1.10 adds a standalone AVX2 Q4_0 kernel with parity tests; P1.11 adds baseline-safe scalar Q4_0 parity on Fedora and T5500, still outside model inference. P1.12a verified mixed v3 Q4_0/Q8_0 export metadata; P1.12b mixed Python reference loading and dense-oracle parity are complete; P1.12c assembly descriptor validation is complete with Q4 inference still fail-closed; P1.12d is next for descriptor-based per-tensor inference dispatch. P1.5a–P1.5d now provide a separate scalar inference binary with no-AVX audit, synthetic Qwen3 parity and mocked X5675-class selection. The normal optimized binary remains AVX2-gated; actual T5500 Qwen3 SAFE_CPU baseline is complete with explicit scope limits; P1.6 dispatch coverage is complete. DOC.6–DOC.11 are complete; DOC.12 remains.
