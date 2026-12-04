# Task index

**Authority:** phase checklists in [tasks/](tasks/README.md) own atomic task status and acceptance evidence. This page is navigation; [ROADMAP.md](ROADMAP.md) is strategic overview.

## Current execution order

| Phase | Focus | Task list | Entry condition |
|---|---|---|---|
| DOC | Documentation and AI-agent governance validation | [DOC track](tasks/documentation-ai-governance.md) | Validate authored structure in actual clients/hosts |
| P0 | Source, hardware, model and baseline inventory | [Phase 0](tasks/phase-0-source-hardware-model-baseline.md) | Start here |
| P1 | CPU portability, runtime dispatch and quantization | [Phase 1](tasks/phase-1-cpu-dispatch-quantization.md) | P1.1–P1.16 CPU dispatch/Q4 work is complete or explicitly deferred; P1.17–P1.19 add CPU-only Inkling loop, controller and tensor-contract references. P1.20 maps official quant types to implemented formats before data-path work. Inkling runtime and hardware safety blockers remain open. |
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

P0.18 accepted the inventory with remaining hardware/runtime gaps explicitly blocked. P0.8 topology capture and P0.13 metadata checks for both the prior IQ3_XS candidate and official IQ3_S fixture are complete. P0.7 V100 physical integration, P0.10 idle/locked RTX runtime and P0.11 complete `llm.asm` Inkling/GPU regression remain blocked. The latest locked sample found the RTX 99% utilized and each V100 with about 14.8 GiB allocated by an existing `llama-server`. P0.11a added a pinned upstream llama.cpp Inkling IQ3_S CPU reference baseline; P0.15a explicitly confirmed 192 upstream Pi-LoRA tensors load on T5500 CPU; P0.11b documented the source-backed Inkling2Loop gap and acceptance contract; P0.11c added deterministic base/adapter token and top-k logit fixtures on the T5500. These do not add project runtime support or semantic quality evidence. P1.17–P1.19 add tested CPU-only loop/state/controller references and validate 156 actual query/controller tensor descriptors. P1.20 maps official quant types to implemented formats before data-path work. GPU and hybrid work remain closed. P0.11 established pinned Qwen3 CPU baselines on Fedora AVX2 and T5500 SAFE_CPU. P1.1–P1.4 established ISA gating and a provisional Fedora Q8 affinity/thread matrix under shared load; P1.7–P1.9 pinned Q4_0 rules, added the reference quantizer, and completed v3 tensor metadata; P1.10 added an AVX2 Q4_0 kernel; P1.11 added baseline-safe scalar Q4_0 parity on Fedora and T5500. P1.12 enabled mixed Q4/Q8 v3 inference after tied/untied and AVX2/SAFE_CPU matrices passed. P1.13 passed the Qwen3 quality screen for Q4 embeddings with Q8 projections; all-Q4 failed. P1.14 measured the passing mixed candidate against Q8 on both targets. P1.15 defers additional formats; P1.16 documents support boundaries. Inkling model loading in `llm.asm` and GPU execution remain gated. P1.5a–P1.5d provide a separate scalar inference binary with no-AVX audit, synthetic Qwen3 parity and mocked X5675-class selection. The normal optimized binary remains AVX2-gated; actual T5500 Qwen3 SAFE_CPU baseline is complete with explicit scope limits; P1.6 dispatch coverage and DOC.6–DOC.12 are complete. P2.1 mapped all current PTX entries and found the T5500 CC7.0 V100 below the normal module's CC8.0 floor. P2.2 added lock-protected, read-only GPU inventory reports for both targets; load tests, profiling, Q4 prototypes, Volta work and multi-GPU loads remain gated.
