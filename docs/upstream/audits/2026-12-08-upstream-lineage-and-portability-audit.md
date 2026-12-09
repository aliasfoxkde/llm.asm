# Upstream lineage and backend portability audit

**Date:** 2026-12-08  
**Repository:** aliasfoxkde/llm.asm  
**Audit branch:** planning/upstream-lineage-sass-portability-2026-12  
**Base:** planning/inkling-cpu-quant-hybrid-autotune at 359734b109ef27b5ef96dc46b8298fe3fde613da  
**Audit type:** remote GitHub repository, documentation, branch, task and upstream-source review

## Executive assessment

The fork has two separate engineering challenges:

1. The active branch already contains substantial CPU quantization and model-backed operator validation, plus independently evolving PTX/Volta/GPU-memory work. The product-level gaps—runtime integration, regression/CI hardening, build-system maintainability and broader model support—are already allocated to the active implementation and existing follow-on plans.
2. Architectural upstream has grown into a different GPU execution system under 00-engine: hand-assembled NVIDIA SASS, direct NVRM paths, static Linux engines and a bare-metal UEFI stack. This is not a drop-in replacement for the fork's PTX plus CUDA Driver API backend.

The best second-agent scope is therefore **upstream lineage observability, algorithmic reference research and compatibility/portability decisions**. This work produces reusable knowledge and tooling without editing active runtime files or competing for hardware.

## Repository and branch snapshot

| Item | Captured state |
|---|---|
| Fork | aliasfoxkde/llm.asm |
| Default branch | main at 21722c5b55a20e9c4af3b636289b1982027a2d43 |
| Immediate PTX lineage | ryasrk/llm.asm main at the same commit as local main |
| Architectural upstream | alesha-pro/llm.asm main at 4329d9dd47dbe6484dba1863e0409ae3583f8409 |
| Active implementation branch | planning/inkling-cpu-quant-hybrid-autotune |
| Active head at branch creation | 359734b109ef27b5ef96dc46b8298fe3fde613da |
| Active branch relation to local main | 854 commits ahead, 0 behind |
| New research lane | planning/upstream-lineage-sass-portability-2026-12 |

The previous 2026-12-07 audit measured the active branch at 684 commits ahead. The live comparison at this audit measured 854 ahead. Never reuse an old ahead/behind number without refreshing the refs. A branch name beginning with planning/ does not mean it is documentation-only.

The active Phase 1 checklist is now at P1.439. The new SSSE3 IQ4_NL×Q8_0 down-projection candidate has scalar fallback and parity evidence, but promotion remains blocked on an uncontended T5500 two-host gate. P0.19b.2 is an active CPU-only quality pilot; the latest recorded integrity snapshot had base Qwen4 and Pi-Agent arms at 100/100 and Inkling at 78/100, with integrity checks passing but no quality score or aggregate computed. Do not interrupt these jobs.

The RTX 5060 Ti was unavailable for project work at the last lock-held inventory: another process retained approximately 15 GiB of the 16 GiB device allocation. No project CUDA context or kernel was launched. The T5500 has narrow bounded GPU1 authorization under its existing power cap, but sustained/dual-GPU stress remains blocked by unresolved physical power/carrier evidence. This research lane requires no device activity.

## Existing parallel scopes to preserve

Three draft PRs were open during the audit:

- [PR #1](https://github.com/aliasfoxkde/llm.asm/pull/1): Inkling GGUF and DFlash2 research/plan.
- [PR #2](https://github.com/aliasfoxkde/llm.asm/pull/2): Qwen4, LFM2.5, Engram, VIVERE, speculation, mobile and broader platform roadmap.
- [PR #3](https://github.com/aliasfoxkde/llm.asm/pull/3): queued Phase 7 Inkling CPU runtime integration and Phase 8 engineering quality/CI.

The existing P0/P1 CPU validation, P2 PTX/Volta, P3 residency/staging/hybrid, P7 runtime and P8 engineering quality work owns the overlapping implementation areas. This branch may inspect those designs and cite their task files, but may not edit their code or task registers.

## Current capability boundary

### Evidenced in the fork

- CPU Qwen3 inference with safe/optimized ISA dispatch and Qwen3 regression evidence.
- PTX GPU inference through the CUDA Driver API on validated CC8+ targets.
- A separate experimental Volta PTX build, with Qwen3-0.6B Q8_0 execution and same-host logits parity on V100 GPU1.
- OpenAI-compatible server endpoints and KV snapshot facilities documented in the GPU guide.
- Extensive GGUF tensor and quantization validation plus model-backed Inkling operator/reference slices.
- GPU route guards, bounded asynchronous staging and CPU-managed residency metadata.
- A broad research roadmap for Qwen4, LFM2.5, Engram, DFlash2, mobile and heterogeneous execution.

### Explicitly not established

- Full Inkling prompt-to-token runtime with runtime-owned cache mutation and generation.
- Qwen4 or LFM2.5 execution in this fork.
- A production SASS backend in this fork.
- PTX runtime validation on the occupied RTX 5060 Ti.
- A general V100 model path beyond the specifically validated experimental Qwen3 subset.
- Full dual-GPU execution, production expert residency or end-to-end hybrid scheduling.
- A demonstrated advantage from replacing the PTX backend with SASS.

## Main findings

| Priority | Finding | Risk | Response in this branch |
|---|---|---|---|
| Critical | Architectural upstream has added a materially different SASS/NVRM runtime. | Blind cherry-picks or wholesale merges can replace driver interfaces, launch contracts and backend assumptions. | Pin source revisions and build read-only drift tooling. |
| Critical | PTX JIT and hand-assembled SASS have different compatibility and maintenance contracts. | JIT success or SASS decode can be mistaken for backend support. | Build evidence-labelled device/driver/ISA compatibility matrix. |
| High | Basalt and llama.cpp have detailed expert-residency and MoE cache strategies. | A second agent may duplicate active P3 work or import unsafe memory movement. | Study state machines and failure boundaries only; no implementation. |
| High | vLLM's KV/offload architecture has strict scheduler/manager/worker boundaries. | Runtime changes can acquire cross-layer coupling and block latency-sensitive threads. | Extract responsibility/ownership rules into a future architecture decision record. |
| High | Speculative decoding methods have different draft heads and probability semantics. | A generic draft path can conflate DFlash2, DSpark, MTP and EAGLE. | Record explicit algorithm contracts and reference parity requirements. |
| High | Model container format and architecture support are separate. | A parser can accept data that the model runtime cannot execute. | Map parser, conversion, operator, model graph and E2E support independently. |
| Medium | tinygrad provides high-level graph/compiler and schedule experimentation. | Adding a general graph compiler would expand scope without a demonstrated need. | Use as an offline prototype/reference, not a production dependency. |
| Medium | LiteRT separates NPU graph compilation from runtime dispatch. | Mobile delegate coverage may be mistaken for exact-device LLM support. | Verify LiteRT-LM and Qualcomm support on the precise target before any mobile port. |

## Recommended architecture posture

Keep the existing PTX backend as an independently validated production line. Treat upstream SASS as a candidate separate backend and an algorithm reference—not a replacement.

The default strategy is:

1. **Keep PTX primary.** Adopt algorithms and optimizations through independent NASM/PTX implementations with numerical parity.
2. **Treat SASS as separate.** Any future SASS backend needs its own loader, target manifest, instruction/scoreboard verifier, hardware matrix, test suite and promotion gate.
3. **Use reference engines as algorithm sources.** Basalt, vLLM, llama.cpp, tinygrad and LiteRT should inform designs, not become linked runtime dependencies.
4. **No generic abstraction in advance.** Only introduce a shared backend interface after at least two real implementations expose the same verified operator contract.
5. **Prefer narrow vertical slices.** One model, one backend, one operator or scheduling path, one oracle and one target at a time.

## Required deliverables

The new agent lane must deliver:
1. immutable source pins and a repeatable local lineage/diff report;
2. a file-path/subsystem upstream change classification;
3. algorithm extraction notes for the five requested reference repositories;
4. PTX-versus-SASS execution-contract comparison;
5. device-specific compatibility matrix for RTX 5060 Ti and V100;
6. model/container/quantization compatibility matrix;
7. provenance and license ledger;
8. keep/adapt/port/defer/reject ledger and architecture decision record.

A production kernel port is explicitly not required.

## Audit limitations

This is a remote source/document/branch review. No local checkout, NASM build, PTX JIT, SASS assembler/disassembler, CPU benchmark, GPU context, model inference, sanitizer or CI job was executed. Results described in task files are repository-recorded evidence and were not independently reproduced here.

The source pins are in [source-lock.json](../source-lock.json). Refresh all remote refs before acting.
