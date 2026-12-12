# llm.asm roadmap: research phase 2

**Task authority:** atomic task status and evidence live in [TASKS.md](TASKS.md) and [phase checklists](tasks/README.md). This roadmap is strategic overview, not a competing tracker.

**Documentation architecture:** [docs map](README.md), [feature matrix](FEATURES.md), [agent instructions](instructions/AGENT.md), and [engineering practices](PRACTICES.md).

Branches: main holds the inference engine and roadmap. The Temper harness lives on the harness branch; kernel wins reach main only through reviewed promotion/merge or cherry-pick.

Status vocabulary: todo · doing · done · blocked · dropped. A plan status is not proof of implementation; acceptance evidence is required.

## Existing baseline (2026-11-29)

Ternary-Bonsai-1.7B, RTX 5060 Laptop (8 GB, sm_120), WSL2. llama.cpp = PrismML prism-b12232.

| | llm.asm | llama.cpp |
|---|---:|---:|
| decode, short context | ~345 tok/s | 286 |
| prefill pp512 | ~12,200 (kv8 ~12,400) | 8,942 |
| prefill 4096 | ~8,100 (kv8 ~9,000) | |
| max context | 32,768 | |
| peak VRAM @32K | FP32 7.8 GB, FP16 4.3 GB, int8 2.5 GB | |
| prefill KL vs FP32 (120 prompts) | 2.5e-4 | |
| wikitext-2 PPL 20x512 | 20.0709 (F16 ref 20.0816) | 20.0751 |

These are historical results from a different target system; they are not new baselines for the current hardware.

## Existing candidate tasks

R1–R15 remain tracked in the prior roadmap history: agent-aware KV, Responses API, KV quantization/context, local RLM, speculative decoding, GPU grammar masks, Temper, code-mode gateway, KV document files, LoRA/parametric memory, capability-enforced agent OS and sleep-time memory consolidation. Their live status should be reconciled with the active implementation branch before execution.

R16 (proposed, moeshift research): **Optional SSD-backed MoE expert working set** — versioned expert store, bounded SSD→host→GPU path, phase budgets, demand cache and advisory lookahead ([tasks](tasks/2026-12-moeshift-integration.md), [audit](research/2026-12-moeshift-ssd-expert-offload.md)). Status: todo (R16.0 gate); R16.0 must prove a resident MoE baseline and measured capacity case before R16.1–R16.10 implementation.

R17–R24 (proposed, prefill-decode research): a phase-specialized execution and state-ABI program — R17 versioned execution-state ABI and memory-lifetime contract; R18 prefill/decode phase-representation feasibility; R19 Blackwell NVFP4 PTX/JIT feasibility; R20 offloaded disaggregated prefill (blocked on evidence); R21 model-specific learned KV compaction; R22 pair-specific cross-model state bridge; R23 optional Linux NVIDIA-driver transport qualification; R24 neural drafter adapter and batched target verification. See [state-ABI architecture](architecture/phase-specialized-execution-and-state-abi.md), [research](research/2026-12-10-prefill-decode-state-infrastructure.md), [tasks](tasks/2026-12-external-inference-systems.md) and [handoff](handoff/2026-12-external-inference-systems.md).

## Current workstream: two-system CPU/GPU, memory and autotuning

| System | Hardware | Intended role |
|---|---|---|
| Fedora workstation | Intel i5-13600K, RTX 5060 Ti 16GB, 32GB RAM | AVX2 CPU and CC12.0 GPU |
| Dell Precision T5500 | Intel Xeon X5675, 2× V100 16GB, 96GB RAM reported | SSE4.2-safe CPU, CC7.0 Volta and multi-GPU research |

### Primary candidate workload: Qwen4-35B-A3B

The user selected Qwen4-35B-A3B as the primary future support and comparison target for Infra, specifically the ISTA-DASLab GSQ-RCO model and James Arslan Pi-Agent v2 adapter. The requested ISTA artifact and adapter hashes, plus CPU/bounded GPU1 upstream reference data, are recorded in [Qwen4 research](research/2026-12-05-qwen4-model-target.md) and [P0.19f report](history/2026-12-07-qwen4-ista-pi-baseline.md). No Qwen4 path exists in this fork, and expected superiority over Inkling on every metric remains a hypothesis. Keep Qwen3 and Inkling evidence as references while support is planned and tested.

Upstream llama.cpp added its own Qwen4 model implementation in December 2026, but that does not make this repository's Qwen3-specific assembly loader/forward path Qwen4-compatible. Future optimization should target the measured Qwen4 dataflow: PLE residency and sparse lookups, Gated DeltaNet state updates, Qwen Sparse Attention index/gather, four-stream gated residuals, and routed expert projections. The user authorized GPU1 use; P0.7 still blocks expanded or sustained load until the observed 188 W sample and physical power/carrier records are resolved, while P0.10 continues to gate RTX runtime.

Critical gates: no AVX2 assumption on X5675; current PTX guide's CC8.0+ path does not imply V100 CC7.0 compatibility; verify T5500 power, cabling, cooling and slots before stress testing. CPU dispatch of VRAM-resident expert work does not mean CPU computes against VRAM. Host-mapped table reads still cross the interconnect.

| Phase | Focus | Checklist |
|---|---|---|
| P0 | Source, hardware, model and baseline inventory | [P0](tasks/phase-0-source-hardware-model-baseline.md) |
| P1 | CPU ISA dispatch, Q8/Q4 and quality validation | [P1](tasks/phase-1-cpu-dispatch-quantization.md) |
| P2 | RTX/Volta compatibility and multi-GPU | [P2](tasks/phase-2-gpu-architecture-multigpu.md) |
| P3 | Shared host tables and expert residency | [P3](tasks/phase-3-shared-memory-expert-residency.md) |
| P4 | Autotuning and persistent profiles | [P4](tasks/phase-4-autotuning-profiles.md) |
| P5 | Configuration, CLI and dashboard | [P5](tasks/phase-5-configuration-ux.md) |
| P6 | ARM64, Android and low-power mobile/edge inference | [P6](tasks/phase-6-arm64-android-mobile.md) |

Recommended sequence: P0 -> P1/P2 baselines -> P3 -> P4 -> P5. P6 is future/stretch, downstream and optional. See the [full implementation plan](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md), [heterogeneous memory research](research/2026-12-03-heterogeneous-memory-residency.md), [CPU quantization research](research/2026-12-03-cpu-quant-hybrid.md), [benchmark protocol](benchmarks/README.md), and [feature matrix](FEATURES.md).

## Future scope and stretch goals

| Candidate | Priority | Scope and gate |
|---|---|---|
| Architecture-neutral backend/tensor/memory interfaces | Foundational | Capability negotiation and explicit ownership; avoid x86-only assumptions |
| Linux ARM64 CPU inference | Future | AArch64 baseline, NEON, runtime HWCAP dispatch and ARM quantized kernels |
| ARM dot-product/I8MM | Stretch | Runtime-detected optional tiers only |
| Android NDK arm64-v8a | Stretch | Native CPU inference first; device and memory validation |
| Phone as dedicated local AI server | Stretch | Small quantized models, authenticated LAN API, visible lifecycle and thermal limits |
| Adreno Vulkan | Exploratory | Actual device probe, operator coverage and sustained-performance proof |
| Qualcomm Hexagon/QNN | Exploratory | Exact SM6475 and SDK support must be verified |
| Energy/thermal-aware scheduling | Future | Useful completed tokens per joule, sustained thermals and safe throttling |
| ARM edge-node discovery/cooperative inference | Long-range | Authenticated capability exchange and transfer-aware scheduling |
| Workstation + phone inference pool | Long-range | Must beat local-only baseline after network and coordination costs |

The initial handset is a feasibility target, not a support claim. Virtual RAM is not physical model memory. Do not promise NPU/GPU delegation or indefinite Android background execution. See [ARM64/Android research](research/2026-12-04-arm64-android-mobile.md) and [P6 tasks](tasks/phase-6-arm64-android-mobile.md).

## Open questions

- Exact Inkling checkpoint, adapter, tensor types and model execution semantics?
- Which Qwen4 PLE/MTP/vision sidecars and serving configuration are paired with the active T5500 GGUF shards?
- Which source/build, prompts, timing window and quality protocol produced the existing T5500 Qwen4 results, and can they be compared with Inkling under matched conditions?
- Does the checkpoint contain PLE/Engram, runtime n-gram cache, or both?
- Is the T5500 dual-V100 configuration physically safe and what PCIe/P2P topology is negotiated?
- Can a Volta subset run the target model or is V100 only a research target?
- Does CPU gather plus batched H2D beat mapped-host random reads?
- Does hybrid expert execution beat the best single backend?
- Which quantization/KV settings lie on the quality/throughput/memory Pareto frontier?
- Which CPU extensions and sustained Vulkan features are present on the exact SM6475 handset?
- Is SM6475 supported by a current QNN SDK and which model operators are delegated?
- What sustained tokens/joule and thermal envelope does the phone achieve?
- Can Android maintain an explicitly user-started local server under Doze and OEM policies?
- Is SSD-backed expert offload justified for any currently supported llm.asm MoE model/backend? R16.0 must establish the exact model, router, quantization, resident reference, memory deficit and measured SSD/host-to-device/energy budget before implementation. If there is no executable MoE baseline, stop and record the missing prerequisite.
- Phase-specific weight representations may improve low-bit prefill/decode, but the current PTX backend must prove NVFP4 Driver-JIT feasibility before R19 is treated as implementable.
- ODP streams prefill weights, not KV. Do not conflate the DQ weight-offload pipeline with KV cache tiering or LatentPort's learned attention-state compaction.
- LatentPort cross-model transfer is directional and model-pair-specific; its current paper does not establish general portability or free-generation equivalence.
- nvdriver's Blackwell 2 support is partial; no production NVIDIA-driver replacement is in scope for llm.asm.

## Progress log

Newest first; one line per meaningful step, with commit.
- 2026-12-10 — research: assessed Ember Engine, IST-DASLab disaggregated quantization, nvdriver and LatentPort; added the typed state ABI / phase-specific execution proposal and R17–R24 implementation gates on research/prefill-decode-state-architecture-2026-12 (documentation-only; no runtime behavior changed).
- 2026-12-09 — R16 research refresh: tightened the MoEShift audit, verified related-paper claims and limitations, formalized the R16.0 GO/NO-GO/INCONCLUSIVE gate, split implementation into R16.1–R16.10 atomic milestones, and expanded correctness, lifecycle and benchmark requirements. Documentation/planning only; no runtime implementation or hardware benchmark was performed (see research PR history).
- 2026-12-09 — P4.13 partial: added a nine-axis Pareto frontier and weighted comparison CLI with complete-metric enforcement. Synthetic fixtures demonstrate explainability, but real candidate evidence lacks the complete matched metric vector, so P4.13 remains open and no profile is selected. See the [audit](history/2026-12-09-p4-13-multimetric-pareto-audit.md), [format](formats/pareto-profile-comparison-v1.md) and [synthetic output](history/evidence/2026-12-09-p4-13-pareto/); commit `74831c2`.
- 2026-12-09 — P4.14 partial: proved that the staged ISTA Qwen4 IQ3_XXS target and RadixArk DFlash2 Q4_0/Q8_0 drafts execute together in isolated upstream llama.cpp on GPU1. Q4_0/7 exact-text runs measured 138.96 tok/s warm median versus 75.08 target-only; Q4_0/5 diverged on the fixed prompt. This is not `llm.asm` support, broad quality evidence or a safe sustained benchmark: sampled power reached 154.78 W against the configured 150 W cap. P4.14 remains open with P0.7. See the [report](history/2026-12-09-p4-14-qwen4-dflash2-reference.md) and [raw evidence/manifest](history/evidence/2026-12-09-p4-14-qwen4-dflash2/); commit `e2564bf`.
- 2026-12-09 — P4.12: integrated opt-in `--safety-state` into the Qwen3 CLI runner. Hysteresis, cooldown, lock-serialized atomic state, active-session leases, last-known-good tracking and immediate/deferred rollback pass state-machine and runner fault tests. This is one-shot runner coverage, not long-lived server integration; no GPU workload ran. See the [report](history/2026-12-09-p4-12-runtime-profile-safety.md) and [state contract](formats/runtime-profile-safety-v1.md); commit `648ec82`.
- 2026-12-09 — P4.11: added structured dependency snapshots and selective invalidation for CPU/GPU model inference and table lookup records. The matrix isolates driver/GPU topology changes to GPU records, table changes to table lookup, and model quant/adapter changes to both model backends; unknown required inputs fail closed. Seven deterministic tests and a captured driver-change example pass. Legacy P4.10 archives lack structured snapshots and the checker is not yet wired into store reuse. See the [report](history/2026-12-09-p4-11-selective-invalidation.md), [format](formats/bounded-search-dependencies-v1.md) and [evidence](history/evidence/2026-12-09-p4-11-invalidation/); commit `d1e33d4`.
- 2026-12-09 — P4.10: added a versioned bounded-search artifact store with canonical CPU/GPU search identity, immutable copied logs, checksums, best/near-best configs and descriptive repeatability. Archived the nine-probe T5500 CPU and GPU1 results; both verify and restore with zero probes when hardware/model/runtime/source identities match. The CPU result selected six threads; the GPU result selected four with four near-best alternatives. Persistence is explicit, confidence is descriptive rather than a statistical interval, and profiles are not auto-applied. See the [report](history/2026-12-09-p4-10-search-artifact-store.md), [format](formats/bounded-search-artifact-v1.md) and [archive](history/evidence/2026-12-09-p4-10-search-store/); commit `b9fe7f8`.
- 2026-12-09 — P0.19f.7 (`8fa0496`): validated the exact ISTA Qwen4 IQ3_XXS GGUF through a lock-protected upstream llama.cpp chat server on V100 GPU1. Four deterministic 50/128-token requests matched; warm decode median was 73.88 tok/s, with six inference threads and a 0.57-core average process sample. The semantic chat smoke stopped normally. GPU0's hosted server stayed untouched; GPU1 returned idle. An instantaneous 155 W sample against the configured 150 W limit keeps P0.7 open. This proves upstream execution only, not `llm.asm` support. See the [report](history/2026-12-09-qwen4-ista-gpu1-chat-smoke.md) and [work record](history/2026-12-09-ai-work-p0-19f-7.md).
- 2026-12-09 — P4.9b.3: added and validated a capability-gated bounded GPU evaluator. Three 9-probe Qwen3 Volta searches on T5500 GPU1 completed in ~12.6s each under a 60s cap; all outputs matched. Final-run telemetry sampled 25–57W, 41–47°C, 0–58% SM and 0–919MiB framebuffer; GPU1 returned to 0MiB/0%, and GPU0 remained hidden with its hosted service resident. Four and five host threads alternated as search leaders, so no stable optimum is claimed. This verifies the Qwen3 GPU1 calibration path only, not Inkling/Qwen4, GPU0, or GPU kernel tuning. See the [GPU search report](history/2026-12-09-p4-9b3-t5500-gpu-search.md) and [work record](history/2026-12-09-ai-work-p4-9b3.md).
- 2026-12-09 — P4.9/P4.9b CPU milestone: completed the capability-gated bounded search loop on the T5500 using Qwen3 SAFE_CPU. Nine hierarchical probes completed in 88.961s/180s with identical greedy outputs; six threads led at median 5.37 prefill / 4.31 decode tok/s. GPU0 stayed untouched (hosted service resident), GPU1 remained idle; this is not an Inkling/Qwen4 or GPU result and does not establish a stable optimum. At that point P4.9b.3 remained open; it was completed in the later GPU milestone above. See the [CPU run report](history/2026-12-09-p4-9b2-t5500-cpu-search.md) and [AI work record](history/2026-12-09-ai-work-p4-9b2b.md).
- 2026-12-05 — P0.19a: inventoried the T5500 Qwen4 target and existing user benchmark files through a read-only script. The active target is Unsloth UD-Q3_K_XL at a cached revision; historical sweeps include roughly 195 aggregate tokens/s at 12-way/64K settings, but lack complete build/protocol provenance. Current V100s were idle; P0.7 remains closed. Qwen4 is now the requested target preference, not an `llm.asm` capability or proven all-metric winner.
- 2026-12-07 — P0.19f: staged and hash-verified the requested ISTA GSQ-RCO IQ3_XXS, shared BF16 n-gram shard and Pi-Agent v2 adapter; captured three-repeat upstream CPU prefill/decode numbers, three fixed-request base and adapter runs, and one eight-layer GPU1 adapter smoke. GPU1 peaked at 61 W/47 °C and returned to idle. The earlier 188 W sample and physical power/carrier qualification remain unresolved; no quality or optimum-performance claim is made.
- 2026-12-07 — P0.19g: verified a deterministic OpenAI-compatible `tool_choice=required` response from the exact model/adapter on CPU; it returned valid `add(1,1)` arguments. One request measured 2.491 tok/s prompt and 1.947 tok/s decode. This is an upstream protocol smoke, not agent-quality evidence.
- 2026-12-07 — P1.333: composed the baseline-safe Q8_K packer and Q4_K row API across eight captured tokens; all 24,576 outputs match upstream within 9.54e-6 and assembly/C exactly. P1.334 corrected the layer-0 SWA K normalization branch; P1.335 captured the normalized input/raw projection/Kcur callback; P1.336 validates 8,192 CPU projection outputs with exact assembly/C parity and max upstream error 9.54e-6. P1.337 audits V SWA behavior; P1.338 captures the raw projection and RMSNorm callback; P1.339 validates 8,192 outputs with exact assembly/C parity and maximum upstream error 8.11e-6. Next P1.340 audits relative-position projection. No GPU or full-runtime claim.
- 2026-12-04 — P0 follow-up: T5500 telemetry recovered (NVML/module versions match), P0.8 topology is complete, and P0.13 cross-checked all 724 GGUF tensors through Python and ggml C API readers. P0.7 physical V100 safety and P0.10 RTX idle/lock gates remain closed; no GPU workload was started. See the [P0 follow-up record](history/2026-12-04-p0-followup.md).
- 2026-12-04 — P2.1: statically mapped all 30 current PTX entries, host dispatch paths, instruction floors and driver requirements. The normal module is CC8.0+, so V100 CC7.0 requires a separate kernel path; PDL is CC9.0+. No kernels were loaded or run. See the [capability matrix](knowledge/gpu-kernel-capability.md).
- 2026-12-04 — P2.2: added lock-protected read-only GPU inventory reports for both hosts, including PCI sysfs link state, BAR1, static architecture eligibility and explicit no-backend-selected status. RTX remains busy and the V100 is below the current PTX target; no CUDA context or kernel was used.
- 2026-12-04 — P6 planning: added ARM64/Linux, Android and phone-as-local-server stretch scope; created 14 atomic tasks, device feasibility research, backend caveats and energy/thermal/security acceptance gates. Documentation only.
- 2026-12-03 — DOC: established layered documentation and AI workflow system, atomic P0–P5 checklists, governance tasks, agent instructions, work records, skills, tool inventory, memory/knowledge/history and templates. Client skill discovery and host tool availability remain unverified.
- 2026-12-03 — Planning: documented Fedora i5/RTX 5060 Ti and T5500/X5675/dual-V100 targets, Volta/SSE4.2 constraints, physical safety gates, source lineage, shared host-table access and expert residency. Documentation only.
- 2026-12-03 — Planning: added CPU quantization, hybrid execution, benchmark protocol and first-run autotuning workstream.
- 2026-12-01 — GPU sampling: temperature + top-p on GPU; parity tests passed (84/84 CLI, 8/8 server, 200/200 kernel); sampled decode +22–24% in reported tests.
- 2026-11-30 — R10: promoted Temper matmul_t2q_mma3 vectorized scale-load win; replicated x1.032 and regressions passed.
- 2026-11-29 — R10: Temper runs, search frontier, parallel proposer controls, GPU lock and quality gates implemented; see commits and experiment artifacts.
- 2026-11-29 — R1: KV snapshots for CPU/GPU, checksums/model hash, bit-identical restore; 147 checks passed.
- 2026-11-29 — R2: /v1/responses with streaming, tools, previous_response_id and JSON formats; 15 tests and Codex CLI tool round trip.
- 2026-11-29 — GPU tensor-core prefill, opt-in PDL and INT8 KV work; historical measurements in prior records.


## Roadmap status and project identity clarification

This roadmap is actively being worked on and should be treated as an evolving research/development plan, not a frozen delivery contract. The possible future name **MaxInfra** is exploratory only; no repository rename, project rename or branding decision has been made.

## External benchmark context — separate llama.cpp project

The user also maintains a separate llama.cpp fork/project and benchmark session. Its measurements are useful comparative context for hardware planning, but are **not llm.asm results**, do not establish llm.asm performance, and must not be copied into llm.asm performance claims.

Reported by the user on 2026-12-04:

| Platform | Configuration | Reported result |
|---|---|---:|
| Dell T5500, 2× V100 16GB | Local llama.cpp aggregate throughput | ~200 tok/s aggregate |
| Modal, single H100 | 8 concurrent sessions | >1,050 tok/s aggregate |
| Modal, single H200 | 8 concurrent sessions | ~1,340 tok/s aggregate |
| Modal, RTX PRO 6000 | Same reported cloud comparison | Lower than H100/H200 |
| Modal H100/H200 | Prefill | ~29k; exact unit/workload definition pending |

The cloud figures are aggregate across eight concurrent sessions, not per-session decode speed. Model, quantization, build flags, timing window, provider configuration and raw manifests are not yet recorded here. See [cross-project benchmark context](research/2026-12-04-cross-project-benchmark-context.md).

### Fedora RTX 5060 Ti expectation — hypothesis, not baseline

The user expects one RTX 5060 Ti 16GB in Fedora to potentially approach the T5500's roughly 200 tok/s local llama.cpp aggregate result from two V100 16GB cards. This is a reasonable test hypothesis, not a guaranteed outcome. The 5060 Ti is a newer single GPU but has 16GB rather than the T5500's aggregate 32GB VRAM; two V100s can offer substantially more aggregate memory bandwidth, while model sharding, inter-GPU transfers, kernel quality, batch/concurrency, context and model fit can materially change the result.

Do not infer throughput from GPU generation or nominal bandwidth alone. Compare identical model/checkpoint, quantization, context, prompt/output lengths, concurrency, sampling, build revision and quality checks. Report per-session and aggregate decode, prefill, TTFT, latency percentiles, memory and power. A single-GPU run with all weights resident is a different execution regime from a two-GPU sharded run. Measure Fedora before adding a baseline.

## 2026-12-07 P1.438 CPU optimization result

The standalone layer-4 IQ2_XXS×Q8_K gate/up path now has a project-owned SSSE3 implementation selected at runtime, with a scalar baseline and safe fallback for noncanonical `-128` Q8_K values. Seven warmed interleaved pairs on SWARMONE and T5500 passed parity and improved gate/up medians by 92.14% and 88.09%; full-chain medians also fell. This is a CPU-only fixed graph slice. It does not establish Qwen4 or Inkling full-runtime performance and does not change P0.7/P0.10 GPU gates. P0.19b.1 is complete; v7 adds constrained-choice grammar after the unconstrained adapter response exhausted the token cap. The all-arm v7 preflight and adapter cap probe gate the CPU pilot; expanded GPU comparison remains blocked by P0.7/P0.10.


## 2026-12-08 P0.19b v7 constrained-choice gate

V6's adapter cap probe produced an invalid 8,742-character response after exhausting 4,096 tokens, so no score was accepted. Commit `8571d89` adds item-specific GBNF choice grammar and fail-closed scoring/probe checks. The v7 all-arm preflight passed on T5500 CPU0–5; the adapter cap probe passed and the 100-item CPU pilot is running (PID 442520 on T5500 CPUs 0–5). This pilot measures constrained multiple-choice accuracy and CPU performance, not free-form instruction following. GPU0 remains the user's service; P0.7 continues to block expanded V100 loads.


## 2026-12-08 GPU route audit

Commit `b7b1b7a` added a CC preflight to the production GPU host: after selecting CUDA-visible ordinal 0, it queries CC major/minor and rejects CC<8 before primary-context or PTX module initialization. The actual guard was exercised on T5500 physical GPU1 through `CUDA_VISIBLE_DEVICES=1` and reported CC7.0 as unsupported. GPU1 remained idle; no kernel/context was loaded. This prevents opaque late failures but does not add a Volta backend. Bounded upstream single-GPU1 testing under the existing 150 W setting is authorized; sustained stress and dual-GPU remain blocked on physical/power qualification. See the [GPU route audit](history/2026-12-08-gpu-route-audit.md).


## 2026-12-08 P2.7 bounded Volta smoke

Added a standalone CC7.0 PTX vector-add smoke and ran it once on T5500 GPU1 under the configured 150 W limit. The Driver API/JIT path and all 16 output values passed; GPU1 returned to idle. P2.8 then added a separate PTX 6.0/`sm_70` module builder and `gpu-volta` host target, preserving the normal sm_80 build. The Volta module JIT-loaded and resolved all 23 host exports. P2.9 ran pinned Qwen3-0.6B Q8_0 inference on GPU1 at context 256 and 2048. Same-host SAFE_CPU/GPU logits matched (cosine 1.0, max absolute error 3.01e-05, top-1 match, KL 1.86e-12). Five context-256 runs measured median 568.40 tok/s prefill and 483.78 tok/s decode; GPU1 sampled 138.7 W peak under the configured 150 W limit. Throughput remains provisional because P0.19b ran on SMT sibling physical cores. Qwen4/Inkling and multi-GPU execution remain unsupported; sustained and dual-GPU tests remain behind P0.7. See the [P2.8 operator report](history/2026-12-08-p2-8-volta-matvec.md), [P2.9 model report](history/2026-12-08-p2-9-volta-model.md), and [raw evidence](history/evidence/2026-12-08-p2-9-volta-model/).

## 2026-12-08 UUID-pinned Volta route follow-up

The host selects Driver API ordinal 0, so the T5500 instructions now filter to GPU1 by its UUID (`GPU-027a17b6-6c89-5218-6011-b90f4980362d`) before launch. With the exclusive GPU lock held, module loading, Q8/ternary operator oracles, one-token model inference and five repeated eight-token outputs passed on PCI `0000:04:00.0`; every repeated output matched. A separate 1,024-token synthetic prefill completed at context cap 2,048. GPU0 stayed at 14,855 MiB / 0%; GPU1 returned to idle after cooldown. These runs establish bounded route correctness and repeatability, not a new throughput baseline: the CPU pilot was active during this particular run set. P2.13h later records a current-source CPU/Volta baseline after the pilot ended, with the hosted GPU0 service still resident. P2.13 remains partial; quiet-host timing, representative long-context quality, KV variants, ternary full-model coverage and reliability matrices remain open. RTX runtime remains gated by P0.10; sustained and dual-GPU work remains gated by P0.7. See [P2.13a](history/2026-12-08-p2-13a-gpu-uuid-route.md), [P2.13b](history/2026-12-08-p2-13b-volta-repeat.md), [P2.13c](history/2026-12-08-p2-13c-volta-long-prefill.md), and the [later current-source baseline](history/2026-12-08-p2-13h-t5500-current-source-baseline.md).

The route audit also found the generic `gpu-test` target exposed all GPUs, despite holding the shared lock. It now filters to the T5500 GPU1 UUID by default; its sm_80 PTX remains incompatible with V100 and was not launched there. See [generic GPU test route correction](history/2026-12-08-gpu-test-route-default.md).

## 2026-12-08 P3.1–P3.3 host table groundwork

P3.1 adds a native non-owning region descriptor and serialized lifecycle model. P3.2 adds a read-only, demand-paged whole-file mapping with filesystem identity. P3.3 implements the selected Qwen4 PLE CPU hash/index and raw row lookup against caller-supplied metadata, based on a pinned upstream formula. Synthetic tests, an independent Python oracle, ISA audit, sanitizers and a bounded actual-row checksum comparison with `gguf-py` pass. No GGUF parser, BF16 decoding, model/inference integration, direct CUDA mapping, GPU benchmark, or scheduling is claimed. See the [P3.1 contract](planning/2026-12-08-memory-region-contract.md), [P3.2 mapping design](planning/2026-12-08-readonly-file-region.md), [P3.3 source and metadata research](research/2026-12-08-qwen4-ple-lookup-contract.md), and [P3.3 report](history/2026-12-08-p3-3-qwen4-ple.md).
P3.4 adds a bounded backend-neutral reusable staging pool with fake registration failure/retry tests and a test-only CUDA backend. A UUID-pinned one-page V100 GPU1 registration, 512-byte copy-parity and unregister check passed under the exclusive lock. This is not direct mapped-host kernel access or inference integration. NVIDIA recommends pinned allocations be used sparingly for staging because they reduce pageable system memory. P3.5 onward remains open. See the [pool design](planning/2026-12-08-pinned-staging-pool.md).

P3.5a now verifies direct device reads from one read-only 4 KiB file mapping on V100 GPU1, with exact CPU/GPU byte parity and lifecycle cleanup. This uncovered and fixed the need for read-only host registration flags on devices without host page-table access, plus missing device-map slots in the file-region descriptor. RTX parity remains gated by P0.10; no table-scale benchmark or inference integration is claimed. See the [CUDA mapping research](research/2026-12-08-cuda-mapped-readonly-host-pages.md) and [P3.5a report](history/2026-12-08-p3-5a-v100-host-mapping.md).

P3.6a adds a warmed, parity-checked V100 microbenchmark for hot, sequential and random rows from a synthetic 8 MiB read-only mapped file. Its initial CPU-contended results were exploratory. P3.6b.1 then rebuilt the current branch and completed three quiet-host, parity-checked T5500 GPU1 repeats: direct mapped reads measured 299.867/351.811/351.209 µs (hot/sequential/random) versus CPU gather plus synchronous H2D at 660.741/680.747/775.920 µs. GPU1 peaked at 47.83 W sampled and returned idle. P3.6b.2 captured a 32-token prompt using upstream Qwen4 `/apply-template` and `/tokenize`; the model token stream produced 512 source-derived PLE row indices (488 unique rows across 519 actual source pages because the tensor begins at file offset 192) through the project reference contract. P3.6b.3 ran that full trace three times on UUID-pinned V100 GPU1, with exact CPU checksum parity: direct mapped kernel median 36.477 µs versus gather plus synchronous H2D at 131.471 µs. Registering 519 source pages cost 70.760 ms median, so the faster timed kernel does not make cold per-prompt mapping attractive. This is a test-only checksum kernel, not PLE compute or inference; broader runtime-generated traces remain necessary, and RTX comparison remains gated by P0.10. See [P3.6a](history/2026-12-08-p3-6a-v100-mapped-read-benchmark.md), [P3.6b.1](history/2026-12-09-p3-6b-t5500-quiet-repeat.md), [P3.6b.2](history/2026-12-09-p3-6b-qwen4-ple-prompt-trace.md), [P3.6b.3](history/2026-12-09-p3-6b-qwen4-ple-gpu-trace-benchmark.md), and their linked evidence.

P3.7a validates a test-only two-slot async staging pipeline on V100: four 1 MiB gathered batches were submitted over non-blocking streams, each pinned lease remained active through its completion event, and exact row-byte plus checksum parity passed. Peak pinned bytes were 2 MiB and GPU1 returned to 0 MiB. This establishes queue/fence correctness only; no temporal-overlap or throughput result is claimed. P3.7b remains open for runtime integration, fault/backpressure coverage and quiet-host model-path evaluation. See the [P3.7 pipeline plan](planning/2026-12-08-async-staging-pipeline.md), [P3.7a report](history/2026-12-08-p3-7a-v100-async-staging.md), and [raw evidence](history/evidence/2026-12-08-p3-7a-v100-async-staging/).

P3.8a adds a CPU-managed per-device row-cache contract with full key/version identity, collision-safe lookup, LRU/LFU options, frequency/recency telemetry and generation-tagged slots. A follow-up audit found copied leases could incorrectly consume a sibling reference; P3.8a.1 adds fixed lease capacity and unique active lease IDs, with a regression proving eviction remains blocked until every caller releases its own lease. There is still no CUDA cache backend or inference integration, and no policy is selected. P3.8b remains open pending a Qwen4 runtime seam and model-derived traces. See the [P3.8 plan](planning/2026-12-08-hot-row-cache.md), [P3.8a report](history/2026-12-08-p3-8a-hot-row-cache-contract.md), [lease audit correction](history/2026-12-08-p3-8a-lease-audit-correction.md), and [audit evidence](history/evidence/2026-12-08-p3-8a-lease-audit-correction/).

P3.10 adds a bounded, thread-safe host-side expert residency metadata state machine; a follow-up audit P3.10a added safe moves/promotions between host RAM and GPU tiers, with rollback and in-flight lease gating. It records `(model, layer, expert)` identity, bytes, opaque quantization type, caller-defined eviction priority, host/GPU/cold tier, load/move/eviction transitions, device placement and unique in-flight leases. State and capacity tests, diagnostic snapshots, no-AVX audit, ASan/UBSan and ThreadSanitizer pass. This is metadata only: it does not own or transfer weights, choose victims, connect to MoE routing or enable Qwen4/Inkling inference. P3.9 now has one model-tokenizer-derived prompt-prefill trace, but representative generated/runtime traces, executable model integration/backend and stable configuration prerequisites remain open; P3.13 is split into bounded host staging, GPU1 promotion, and model binding. See the [P3.10 design](planning/2026-12-08-expert-residency-metadata.md), [P3.13 staging plan](planning/2026-12-08-cold-expert-staging.md), and [runtime gate audit](history/2026-12-08-p3-runtime-gate-audit.md).


## 2026-12-08 GPU test-target selector correction

A source audit found a gap between the UUID-pinned runbook and the Makefile: all `gpu-volta-*` hardware targets still defaulted `CUDA_VISIBLE_DEVICES` to numeric ordinal `1`. The Make default now uses T5500 GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`; the Volta host sees that as its sole visible device at ordinal 0. This keeps GPU0 hidden and prevents a reboot-sensitive default. Explicit overrides remain available for deliberate alternate-device tests. Static Make expansion and a bounded module-JIT run through the UUID route validate the correction; no performance baseline is claimed. See the [GPU route default fix](history/2026-12-08-gpu-route-default-fix.md).

## 2026-12-08 fingerprint, capability and configuration contracts

P4.1–P4.4b define deterministic hardware/model fingerprints, fail-closed capability preflight, bounded calibration and live GPU checks. P5.1–P5.6 provide a versioned Qwen3 CLI config, offline recommendation and constrained Pareto selector, bounded profile application, a one-command live Automatic calibrate/recommend/apply workflow on T5500, Custom objective-weight capture, and a reversible allowlisted Expert editor. Broad workload profiles and multi-objective score data remain open; unsupported Expert controls are rejected until runtime evidence exists. Qwen4 and Inkling remain upstream-reference-only; the current `llm.asm` model runtime is Qwen3-specific. See the [P4 checklist](tasks/phase-4-autotuning-profiles.md), [P5 checklist](tasks/phase-5-configuration-ux.md), and [runtime config contract](formats/runtime-config-v1.md).


## Future product program: benchmark platform, CSR client and WebOS integration

[P7 benchmark/product plan](planning/2026-12-09-benchmark-platform-product-plan.md) is a planning-only workstream for versioned public benchmark records, privacy-safe community submissions, a generated static benchmark explorer, a separate marketing site, a CSR-first client, and matched deployment-mode studies.

Native / Direct Host is the primary llm.asm performance lane on general host operating systems. The separate long-range ArtCraft-WebOS product is intended to be a bootable ISO-installed operating system; it may manage llm.asm as a local inference provider. Browser/PWA remains an alternate access and trial mode, not the full installed OS deployment. See [WebOS alignment](research/2026-12-09-bootable-webos-alignment.md).

P7 does not claim a universal hardware backend, browser parity, a custom kernel or measured native/OS speedups. Implementation follows ownership reconciliation with PRs #5–#7 and active P3/P7/P8 tasks.
