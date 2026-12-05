# llm.asm platform architecture and research roadmap

**Plan date:** 2026-12-05  
**Status:** Proposed; documentation and research plan only. No new model/runtime feature is claimed implemented.  
**Branch:** `planning/qwen4-lfm25-engram-platform-2026-12`

## 1. Product objective

Build a high-performance, architecture-independent local inference engine that makes the most of available hardware: CPU, NVIDIA GPU, multi-GPU, ARM64, mobile GPU/NPU and optionally pooled machines.

Primary optimization objective:

**Maximize useful, verified task completion per second, byte, joule and dollar, while preserving target-model correctness.**

Do not optimize raw tokens/sec in isolation. A faster model that produces worse code, invalid tool calls, or more reasoning tokens may deliver less useful work.

## 2. Model portfolio

| Profile | Primary model | Intended role | Status |
|---|---|---|---|
| Speed / agent | LFM2.5-24B-A2B; smaller LFM2.5 variants for constrained devices | Fast tool-using agents, throughput demonstrations, edge/mobile exploration | Research target |
| Quality / reasoning | Qwen4-35B-A3B | Stronger reasoning, coding and long-context workflows; Engram research | Research target |
| Looped-MoE research | Inkling-2-Mini | Architecture/loop-state and speculative-decoding research | Existing R16–R22 plan |
| Current regression | Ternary-Bonsai-1.7B | Protect existing PTX path and performance | Existing supported target |

The runtime must select only models whose architecture adapter, tensor formats, tokenizer/template, state/cache, sampling and tests are supported. Profiles are deployment presets over compatible artifacts, not claims that all models run today.

## 3. Architecture boundaries

Keep these responsibilities independent:

1. **Artifact layer:** manifest, model revision, tokenizer/template, tensor metadata, quantization, sidecars (Engram, adapters, draft models).
2. **Format readers:** current .asmbin; general GGUF reader; optional HF safetensors conversion path. Parser support is distinct from model support.
3. **Architecture adapter:** graph/topology, operator sequence, recurrent state, attention/KV, MoE routing, Engram lookup and model-specific semantics.
4. **Kernel backend:** NASM CPU, handwritten PTX/CUDA driver, future ARM64 CPU, Vulkan/Adreno, QNN/Hexagon and other delegated backends.
5. **Memory planner:** VRAM/RAM/disk budgets, expert placement, Engram residency, KV/state, scratch/workspaces, graph pools and prefetch.
6. **Execution scheduler:** operator dependencies, GPU streams, cooperative CPU workers, expert tasks, prefetch and optional multi-session admission.
7. **Speculation subsystem:** draft proposal, target verification, correct sampling, state rollback/commit and policy controller.
8. **Serving layer:** CLI, OpenAI-compatible API, request admission, cancellation, session lifecycle, metrics.
9. **Research/training layer:** VIVERE export, LoRA/speculator training, quantization, distillation and benchmark evaluation. Offline and optional.

Do not begin with a framework rewrite. Extract stable contracts from existing call paths and implement vertical slices.

## 4. Performance modes

### A. Single-request cooperative mode (primary)
One logical request, one authoritative target model/KV lineage, one ordered committed token stream. Multiple workers may execute dependency-safe operator tiles, expert branches, staging, copies or speculative candidate verification. Additional independent requests queue by default.

### B. Multi-session serving (secondary)
Independent user requests with explicit concurrency limits, continuous batching only when supported and measured, per-session latency/fairness reporting. This is not the same as cooperative parallelism.

### C. Multi-GPU
First use multiple GPUs in one node with measured tensor/expert placement and transfer paths. Shared host memory does not mean shared VRAM. Each GPU needs explicit ownership/caching and synchronization.

### D. Multi-machine
Start with request distribution to independent model replicas. Then investigate model/expert parallelism across machines only if network bandwidth/latency, topology and scheduling show a net gain. Avoid synchronous remote Engram row fetch on the decode critical path.

## 5. Shared Engram subsystem (Qwen-specific initially)

The runtime should support independently versioned Engram artifacts:
- model compatibility ID and source checkpoint hash;
- row count, width, hash/index algorithm and version;
- quant format and block layout;
- shard layout and checksums;
- tokenizer compatibility;
- source/training provenance;
- optional auxiliary tables/adapters;
- cache/residency policy.

Initial deployment variants: native BF16, Q8_0, Q5_1 and IQ4_NL. Keep precision independent of base model weight quantization. Capacity changes require learned remapping/distillation; no truncation.

Residency hierarchy:
1. GPU hot-row cache;
2. pinned host RAM;
3. ordinary RAM/mmap;
4. SSD-backed immutable source;
5. optional replicated remote cache (later).

Measure hit rate, row lookup p50/p95, bytes transferred, page faults, cache warmup, memory footprint and end-to-end speed. Start with one process/one GPU, then multi-process and multi-GPU.

## 6. LFM2.5 architecture track

Bring up LFM2.5-24B-A2B as the first alternate architecture for throughput/agent performance:
- freeze official HF and GGUF revisions;
- parse tokenizer/template/sampling defaults;
- inspect short-convolution state and GQA blocks;
- map MoE expert tensor shapes and top-4 routing;
- reproduce official/llama.cpp target-only baseline;
- compare official Q8_0, Q4_K_M and QAD Q4_0;
- implement text-only path first;
- optimize convolution and GQA separately;
- evaluate speculative methods only when compatible and end-to-end beneficial.

Do not assume Qwen Engram or Qwen speculative components apply.

## 7. ARM64 and mobile strategy

Mobile support is a separate staged backend program:
1. ARM64 CPU correctness and SIMD dispatch.
2. Small LFM2.5-family model baseline on Android.
3. Android packaging, storage, thermal and background lifecycle.
4. Adreno/Vulkan or OpenCL delegate after operator coverage is proven.
5. Qualcomm QNN/Hexagon NPU experiments on exact SM6475 device.
6. Selective paging/working-set for larger models as an experiment, not default.

For the user's Moto G Stylus 5G (Snapdragon 6 Gen 3 SM6475, 8 GB physical RAM), do not assume a 24B model fits. Virtual RAM is not equivalent to physical RAM. Start with smaller LFM models; evaluate 24B only as an experimental storage-backed/partial-residency workload. Track download/install size, physical RSS, accelerator memory, peak memory, cold start, read latency, battery/thermal behavior and sustained tokens/sec.

## 8. Cross-project integration

- **VIVERE:** optional offline knowledge extraction and provenance producer. Export normalized claims/teacher signals; llm.asm consumes validated training artifacts, not raw VIVERE internals.
- **Pi-LoRA / agent harness:** request-boundary adapter selection and tool behavior specialization; keep harness wins separate from model intelligence gains.
- **Amortyx:** optional external request routing/compute broker; engine must work independently and not require network access.
- **Temper:** offline/isolated kernel search and promotion gates. A human approves production promotion.
- **OpenCodifier/JEV:** optional workload prior only after auditing evaluation artifacts and false-positive behavior.

## 9. Non-goals and guardrails

- No universal "load any model" claim.
- No direct Engram file transplant between Qwen3.8 and Qwen4.
- No claim that active parameter count equals runtime memory.
- No unverified DFlash2/DSpark compatibility.
- No live quantization slider that implies arbitrary in-place requantization; select prebuilt artifacts.
- No model-weight, private dataset, user conversation or credential commits.
- No performance claim without exact model revision/hash, build, hardware, software, prompt/context, sampling, concurrency, warmup and raw output.
- No cross-machine model parallelism before same-node baselines and network cost model.
- No architecture-specific branches scattered through the existing Ternary-Bonsai path; use isolated adapters and regression coverage.

## 10. Milestones and exit gates

| Milestone | Deliverable | Exit gate |
|---|---|---|
| M0 Audit | Current code map, supported-model matrix, baseline manifests | Existing behavior reproducible; unsupported features explicit |
| M1 Contracts | Artifact manifest, architecture adapter boundary, tensor descriptor | Unit tests and malformed-input rejection |
| M2 LFM baseline | Reference model load/forward and quality suite | Target-only parity within declared tolerance |
| M3 LFM performance | Conv/GQA/MoE profiling and optimized path | Repeatable end-to-end win without quality regression |
| M4 Qwen4 baseline | Text-only reference and Engram correctness | Native reference parity |
| M5 Engram artifact | Sidecar variants and residency/cache | Independent swaps, compatibility checks, quality/latency report |
| M6 Knowledge transfer | VIVERE/Qwen3.8 teacher distillation experiment | Held-out quality gain and no unacceptable regression |
| M7 Speculation | DFlash2/MTP/DSpark/other compatible draft methods | Exact target semantics and end-to-end speedup |
| M8 ARM/mobile | ARM CPU and Android small-model deployment | sustained device benchmark and thermal/RSS report |
| M9 Multi-device | Same-node multi-GPU and request distribution | measured net benefit |
| M10 Adaptive runtime | Autotuned profiles and stable CLI/API | reproducible configuration and safe fallback |

## 11. Definition of done

A model/backend is production-supported only when:
- its architecture and artifact contracts are documented;
- tokenizer/chat template/sampling are verified;
- reference logits and generated outputs pass the declared correctness class;
- memory planning includes all model, cache, Engram, draft and workspace allocations;
- malformed/incompatible artifacts fail safely;
- benchmark reports include raw artifacts and reproducible commands;
- regression tests protect existing model paths;
- docs and model compatibility matrix match actual code;
- fallback and error messages are tested.

