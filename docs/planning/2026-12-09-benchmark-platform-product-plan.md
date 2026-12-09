# Benchmark platform, product website and cross-platform application plan

**Date:** 2026-12-09. **Status:** planning only; no benchmark service, marketing site, browser app or new backend is claimed implemented.  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12. **Task authority:** [P7](../tasks/phase-7-benchmark-product-platform.md).

## 1. Product direction

Build llm.asm into a high-performance local inference engine with a transparent benchmark ecosystem and flexible deployment/application experience.

Three independent engineering surfaces:
1. **Runtime:** native/accelerator execution, CLI/headless service, model correctness and hardware selection.
2. **Benchmark platform:** versioned protocol, local runner, public machine-readable dataset, community submission and generated explorer.
3. **Product experience:** marketing/brand site, docs/download experience and optional CSR app for browser inference, local pairing or remote endpoints.

Long-term cross-project relationship: **AI-native bootable WebOS** in ArtCraft-WebOS. Full-product mode is a signed ISO installed on physical hardware; browser/PWA is secondary access/trial. llm.asm is a local user-space inference provider, not the OS. See [alignment research](../research/2026-12-09-bootable-webos-alignment.md).

## 2. Deployment strategy

For llm.asm on a general host OS, recommend **Native / Direct Host — Performance** for serious users: target-tuned build, direct host driver path, explicit CPU topology/affinity/memory/device policy and safe fallbacks. This is a performance engineering recommendation, not a universal speed guarantee.

For future WebOS, intended primary deployment is a bootable OS image installed from ISO/media, then run directly on supported hardware. The OS owns kernel/driver distribution, system services, hardware management, installer, update and recovery. Do not conflate this with running llm.asm as a process on an existing host OS.

Start WebOS from proven Linux distro/kernel/drivers and reproducible image build. Evaluate immutable/atomic image delivery against declarative system generations. No custom kernel initially.

| Deployment | Role | Benchmark cohort |
|---|---|---|
| Native / Direct Host tuned | Primary llm.asm performance | native-tuned |
| Native / Direct Host portable | General installation | native-portable |
| Installed WebOS | Future OS-owned local inference | installed-webos |
| Live WebOS ISO | Hardware/installer qualification | live-iso |
| Container | Reproducibility | container |
| WSL2/VM | Windows/isolation/dev | virtualized |
| Browser WebGPU | Zero-install local inference | browser-webgpu |
| Browser WASM CPU | Browser CPU fallback | browser-wasm |
| Mobile native | Phone/edge | mobile-native |
| Remote | Explicit user-managed endpoint | remote |

## 3. Benchmark suites

Do not use a universal scalar leaderboard.

| ID | Suite | Workload | Primary measurements |
|---|---|---|---|
| B0 | Capability/bring-up | CPU, GPU/NPU, drivers, memory, op support | eligibility manifest |
| B1 | Kernel/operator | quantize, matmul, attention, KV, gather, copy, sync | latency/bandwidth/correctness |
| B2 | Single request | fixed prompt/output | prefill, decode, TTFT, TPOT, memory |
| B3 | Context scaling | controlled context lengths | throughput curve, KV bytes, OOM boundary |
| B4 | Serving saturation | open-loop arrival/concurrency | req/s, tokens/s, TTFT, ITL/TPOT, p95/p99, goodput |
| B5 | Agent traces | multi-turn growth/tool events | time-to-useful-result, task success, tokens, latency |
| B6 | Quality | logits/KL/PPL/reference and deterministic checks | accuracy class/delta |
| B7 | Efficiency | matched load and measured power | tokens/J, requests/J, watts/thermals |
| B8 | Reliability/capacity | long runs, cancellation, recovery | failure/recovery counts |

Native baseline candidates: llm.asm, llama.cpp, vLLM, SGLang and TensorRT-LLM. Browser baselines: WebLLM and wllama. Eligibility requires same model semantics, tokenizer/template and workload plus quality-gate pass. Pin exact revision/build/driver.

Agent traces must include multi-turn context growth and deterministic tool-result insertion. Public datasets require license/privacy review; never execute arbitrary tool commands.

## 4. Public data/integrity

One immutable versioned record per run. Record protocol/preset/workload hashes, runtime commit/dirty state, executable/build digest, compiler flags, deployment lane, hardware/driver, model/tokenizer/template/adapter digests, quant/KV, sampling, warmups, repetitions, load shape, raw trace, memory, power/thermal, quality/failure/fallback and publication consent.

Initial path:
1. local CLI emits record and raw trace;
2. sanitizer previews fields and redacts identifiers, paths, secrets and prompt/response payload by default;
3. user submits artifact-only GitHub PR;
4. trusted base-branch CI validates data only, never contributor code;
5. human review for outliers; LLM may summarize but cannot certify;
6. accepted artifacts generate static data/pages deterministically;
7. metrics link to immutable run data.

Trust labels: submitted, protocol-valid, independently reproduced, and only with evidence hardware-attested. Protocol validity is not reproduction.

Aggregate repeats by device before cross-device statistics. Show samples, spread and low-sample provisional state. Prevent one host dominating with many repeats.

## 5. Website architecture

Two distinct experiences share one brand system.

**Product/marketing site:** product definition, truthful support state, evidence-backed differentiators, deployment choices, runtime architecture, docs, downloads, roadmap, changelog, security/privacy and community.

**Benchmark explorer:** filters for model/artifact, quant, hardware, backend, deployment, workload, context and concurrency; visible cohort definition/sample count; per-run distributions and percentiles; memory, energy, quality and failure; per-device then cross-device summaries; immutable run details and reproduction steps; dataset download and submit guide.

Suggested routes: /, /benchmarks/, /benchmarks/models/<slug>/, /benchmarks/hardware/<slug>/, /benchmarks/runs/<run-id>/, /docs/, /downloads/, /app/, /roadmap/, /community/, /security/, /privacy/, /changelog/.

Start static-first; accepted JSON generates pages/data. No DB/login/upload API until justified.

## 6. CSR-first application

The CSR app explores benchmarks/hardware, configures providers/profiles, manages browser-local sessions and explicitly connects to browser WebGPU/WASM, paired local native service, future installed WebOS service or user-selected remote API.

UI must work without browser inference or a backend. Browser inference is separate provider, not native PTX packaged in a page. Inference/model parsing/benchmarks run in workers. Use OPFS/IndexedDB/Cache with digest and eviction UX. No localhost scanning. Native pairing uses user action, short-lived token, loopback binding, origin/CSRF checks and least privilege.

Rust/WASM is a candidate for shared domain logic with thin TypeScript host layer. Select framework after accessibility, mobile, bundle/startup, routing, worker and maintenance POC.

## 7. Dynamic hardware/providers

“Runs on any hardware” means discover, verify eligibility, select compatible providers and explain results—not promise every device works.

Capabilities include OS/ABI, CPU ISA/topology/NUMA, GPU/NPU/device/driver/API/features/memory, model/operator/quant/KV requirements and safe memory budget. Reject unsafe paths before execution. Resolve provider at model plan time, not per token. Explain selected path and rejected alternatives. No silent quantization/quality/remote fallback.

Keep backend-specific allocation/sync and kernels explicit. A generic provider contract is validated only after multiple real backends pass the same tests.

## 8. Quality attributes

Correctness/oracles first; reproducible builds; bounded memory; cancellation/failure atomicity; capability-gated dispatch; signed artifacts; least privilege and provenance; explicit privacy consent; accessibility/mobile UX; stable versioned schemas; small modules; automated docs/schema checks.

## 9. Relationship to current work/WebOS

Existing native benchmark protocol and P5 config/UX remain source of truth. P6 owns ARM64/mobile. Before coding reconcile PR #5 sessions, #6 TriAttention, #7 runtime research and P3/P7/P8 ownership. Do not duplicate dashboard or rewrite native benchmark rules.

ArtCraft-WebOS owns bootloader/kernel/distro/ISO/installer, OS update/recovery, system policy and desktop shell. llm.asm owns inference providers and performance evidence. Integrate by versioned service/capability contracts, not source copying or coupled releases. One WebOS machine runs local inference without a separate server.

## 10. Sequence and gates

1. Reconcile source, owners and P5 harness.
2. Define B0–B8, cohort/metric rules and dataset licenses.
3. Define schema and map current harness.
4. Add local manifest/trace, sanitizer and offline validator.
5. Add artifact-only PR submission and trusted CI.
6. Generate static dataset and explorer.
7. Match native tuned/portable/container/VM.
8. Build marketing/docs/download site with evidence-backed claims.
9. Prototype CSR shell/local pairing.
10. Test small browser WASM/WebGPU model.
11. Integrate WebOS only after supported image/device/service contract exists.

No public row without protocol/artifact identity; no mixed-cohort ranking; no marketing number without runs; no universal hardware/browser parity; no invasive tuning without reversible consent; no changes that conflict with active runtime work.
