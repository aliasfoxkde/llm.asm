# llm.asm platform architecture and research roadmap

**Plan date:** 2026-12-05  
**Status:** Proposed; documentation and research plan only. No new model/runtime feature is claimed implemented.  
**Branch:** `research/adapter-aligned-speculation-engram`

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

## 8A. Qwen4 recurrent-depth reasoning

Treat available Qwen4-35B-A3B loop adapters as real research starting points, not generic agent loops. The leading public example repeats a 16-layer middle core (L12–L27) between a one-time 12-layer prelude and coda. It reports trained T=2/T=3 artifacts and an H100/vLLM scorecard. This is a developer result to reproduce, not an llm.asm benchmark. Other public adapters differ in loop window, mixers, LoRA targets and state/cache contract.

Research a user-facing profile mapping: no reasoning = native target/T=0; low = trained T=1; medium = trained T=2; high = trained T=3; XHigh = trained T=4; T=5+ experimental. This mapping is provisional. Keep external thinking and internal loop count independently configurable, then test external-only, internal-only and hybrid modes on identical tasks.

A loop pass is additional model compute. For the cited 12+16+12 layout, logical layer visits scale 40, 56, 72, 88, 104 for T=1..5; actual latency depends on MoE, recurrent state, cache, kernels and bandwidth. The hypothesis is that some internal passes are cheaper than the external reasoning tokens they replace. The proposed ~50% visible-token savings per tier is a benchmark target, not a forecast.

Required sequence: freeze exact base/checkpoint and loop sidecar; reproduce reference wrapper; compare native/looped T=1/2/3; trace pass-specific Gated DeltaNet/QSA/MoE/PLE state; define an artifact manifest; apply harness LoRA; train/validate loop adaptation against that effective target; train/validate T=4/5 explicitly; then evaluate a per-request complexity router. Do not simply repeat a T=3 core to emulate T=4/5 unless the checkpoint was trained for those passes.

## 8B. Adapter-aligned speculative model training

Train the drafter against the final effective deployed target: base checkpoint → harness/task adapter → loop adapter/config (if used) → deployment quantization/runtime profile → target trace capture → draft training. Keep the base immutable and pin adapter order/hashes. LoRA composition is not assumed commutative.

Build a common proposal/refinement/selection/verification/scheduling interface. Compare native MTP, EAGLE-3, DFlash2, DSpark, XPress, Medusa/tree and n-gram/prompt lookup as separate methods. Their neural checkpoints are not plug-compatible. A proposed hybrid may use DFlash2 block proposal, optional Markov/local refinement and calibrated position confidence, plus EAGLE/MTP/ngram candidate sources; one exact target verifier remains authoritative.

Sweep draft lengths 1–12 (later 16/24 only if justified), record per-position acceptance and total draft/refine/select/verify/sync/cache time. Acceptance-aware training (EAL for greedy and overlap/TV-style objective for sampling) should be compared with CE/KL imitation. Do not infer speedup from accepted length alone.

## 8C. Adaptive Inference Controller and OpenCodifier

Add an optional controller before target inference: exact deterministic route/cache → structured/lexical/Engram retrieval → task/domain and complexity estimate → minimum eligible target/loop profile → compatible drafter → target verification → post-task verification/feedback. OpenCodifier is a deterministic decision substrate and optional workload prior, not a replacement for novel reasoning.

Run it in shadow mode first. Exact bypass means independently exact arithmetic/schema/known operation/cache result, not high model confidence. Start routing once per request; per-chunk loop-depth changes wait until state/cache boundaries are proven. Select the cheapest validated profile that meets a quality floor; false-simple routing receives stricter penalties than unnecessary extra compute.

## 8E. Compact internal reasoning and explicit explanation artifacts

Reasoning should not be required to serialize every intermediate step as natural-language tokens. Research trained compact latent workspaces, variable-rate latent compression, learned pause/code tokens and typed intermediate state alongside Qwen4 recurrence. Caveman-style text condensation remains a useful baseline for serialized context/scratchpads, but it is not equivalent to learned latent computation.

Keep internal representation, loop count and user-visible explanation as independent controls. The internal route may use T=0..N plus a trained compact-reasoning profile. A user who asks to "see thinking" receives a concise explanation/audit artifact assembled from verifiable assumptions, sources, tool calls and check results—not a raw activation dump or a claimed verbatim transcript of hidden computation.

Relevant research: Coconut, CoLaR, Latent Thought Flow, SPOT, Discrete Latent Reasoning and 2026 causal analyses of latent reasoning. The causal papers make an important acceptance condition explicit: a latent buffer must demonstrably influence correct task behavior; an attractive or decodable trace is not proof of useful reasoning.

Dynamic reasoning allocation may use OpenCodifier exact routes, a cheap calibrated classifier/small model rung, and post-task verification. Start with per-request routing and select the minimum validated compute profile. Only later investigate per-chunk/per-token loop-depth changes. The user hypothesis that average effort may be medium or lower and that overall speed could improve 2x is a workload-specific benchmark target, not a planning guarantee. Qwen4's model card warns that lower reasoning effort can increase total task time if it causes failures and retries.

## 8D. Engram addressing versus semantic retrieval

Keep native Qwen PLE/Engram direct token-n-gram-to-row addressing separate from VIVERE semantic retrieval. Do not put ANN vector search in front of a deterministic native Engram lookup. Optimize direct row gathering with batching, coalescing, prefetch, hot-row caches, mmap/host residency, transfer overlap and projection fusion.

For VIVERE semantic records, use metadata/lexical narrowing, IVF/HNSW/DiskANN-style coarse navigation where corpus size justifies it, then exact reranking and evidence resolution. Compare exact GPU search at actual corpus sizes; an ANN index can lose on small sets and trades recall for speed/memory. VIVERE extraction is documented as achieved, but downstream verification/retrieval/student-transfer efficacy remains a separate research gate. Claims and hidden-state/cards are different data products; no direct fact-to-Engram row insertion.

## 8F. Cooperative single-stream scheduling and joint budget control

Retain the default design of one logical request, one canonical target-state/KV lineage and one ordered commit stream. The runtime may use multiple dependency-aware workers within that stream. Independent multi-session serving remains a separate mode.

Research a phase-aware WorkerPolicy that assigns CPU intra-op threads, cooperative work-graph width, eligible GPU streams, MoE execution strategy and transfer/prefetch priority independently. It should respond to the measured critical path through prefill, recurrent reasoning, target decode, drafting, verification and cache/state operations. Target verification and canonical commit remain priority work; provisional candidates never mutate target state.

The AIC makes the request-level choice of target profile, external reasoning mode, recurrent depth T, compact latent configuration K/R and compatible drafter. WorkerPolicy makes the execution-phase resource choice. Link them using a versioned execution plan and telemetry contract, not a single overloaded “threads” or “reasoning effort” setting.

Important distinctions:
- CPU threads do not multiply GPU arithmetic capacity.
- GPU blocks/warps/tensor tiles are not host threads.
- Cooperative work width is not independent session concurrency.
- Autoregressive token dependencies remain sequential unless a safe parallel mechanism (for example latent slots or target-verified speculative candidates) exposes additional work.
- More workers can reduce performance through memory-bandwidth, cache, launch, synchronization and thermal contention.

The candidate contribution is a jointly budgeted controller and contention-aware scheduler on local heterogeneous hardware. LOTUS/LLoCoT already cover looped latent-slot refinement; PaPaSpec already covers draft/verify overlap; SpecStream already covers drafting during KV restoration. These must be direct related-work baselines. Do not claim those component ideas as novel.

The objective is quality-constrained successful-task throughput. Report single-request committed tok/s, p50/p95 inter-token latency and successful-task wall time separately from aggregate multi-session throughput. Keep DEVONE and the dual-V100 server results separate.

## 8G. Expert pruning, CodeSec specialists and mixed-bit deployment

The Qwen4 RCO and CodeSec-REAP research reviews provide complementary compression directions:

- Sensitivity-aware mixed-bit quantization allocates more precision to tensors/experts that contribute more to model quality.
- REAP-style structural pruning removes low-contribution routed experts while retaining the remaining experts and router control.
- HOPE adds pairwise expert interaction to pruning decisions.
- RAZOR estimates deletion damage including router refill/replacement and survivor renormalization.

Compare these methods at equal resident-memory budgets. A pruned expert pool is not a sparse-matmul acceleration by itself. If top-8 routing is unchanged, the same number of routed experts still executes per token; expected savings are primarily resident expert weights and possibly weight movement/paging. Measure whether freed memory improves KV capacity, draft-model residency, context, concurrency or end-to-end throughput.

For CodeSec, calibrate across defensive code security and broader coding/agent workloads. Report each CWE and general coding/tool-use regression separately. Treat domain-weighted pruning and separate CodeSec/general expert profiles as research proposals; do not replace the universal model without held-out quality evidence.

Target alignment is mandatory: prune first, then validate or train the effective loop adapter and speculative drafter against the pruned checkpoint. Record the original base, expert prune-set, router state, calibration set, quantization and sidecar hashes in one manifest.

See [the RCO/loop-adapter review](../research/2026-12-qwen4-rco-quantization-and-loop-adapter-review.md), [the CodeSec-REAP review](../research/2026-12-qwen4-codesec-reap-review.md) and QX-01..QX-17 in the task register.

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
| M11 Qwen4 recurrent-depth reference | Reproduce public looped Qwen4 adapter and native target for T=0/1/2/3 | layer/state traces and paired benchmark manifest |
| M12 Harness-aligned loop adaptation | Apply harness adapter, train/validate loop adapter against that effective target | compatible immutable artifacts and quality/latency report |
| M13 Adapter-aligned speculation | Train drafter from final adapted target; sweep 1–12 | exact verifier contract and end-to-end accepted-token rate |
| M14 AIC and complexity routing | Shadow OpenCodifier + calibrated depth/speculation router | lowest-cost profile meeting held-out quality gate |
| M15 Engram / semantic retrieval optimization | Separate direct PLE row path from VIVERE semantic index | recall, memory traffic, p95 latency and evidence-quality report |
| M16 Compact latent reasoning | Reproduce CoLaR/SPOT/DLR-like methods or train Qwen4 compact workspace | causal-use tests, task quality and end-to-end latency |
| M17 Adaptive reasoning/explanation policy | Route loop count + latent compression independently from explanation rendering | lowest-cost validated route; faithful concise audit summaries |
| M22 | Expert pruning and mixed-bit compression | Compare REAP/HOPE/RAZOR and sensitivity-aware quantization at equal memory/quality budgets; validate domain and adapter alignment |

| M18 | Cooperative single-stream trace and critical-path baseline | Instrument serial per-phase/operator execution with machine manifests; reproducible trace and critical-path map |
| M19 | Dependency-aware work graph and elastic WorkerPolicy | Build serial-equivalent work graph and phase-aware worker scheduling; correct state/commit semantics and repeatable gain over best static profile |
| M20 | Joint reasoning/runtime budget controller | Integrate request-level AIC profile with phase-level resource schedule; beat the best independently tuned composition at matched quality |
| M21 | Publication-ready evidence package | Prior-art matrix, preregistered experiments, ablations and clean reproduction; claim-to-evidence audit and reproducible artifact bundle |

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



## 12. Research-paper opportunities and publication gates

The [joint reasoning/throughput research program](../research/2026-12-joint-reasoning-throughput-research-program.md) defines three candidate outputs:

1. **Adaptive recurrent/latent reasoning:** quality-constrained selection among external reasoning, recurrent depth T and latent workspace K/R, with causal latent-use tests.
2. **Cooperative single-stream scheduling:** phase-aware allocation of CPU threads, cooperative work width, GPU streams, expert execution and safe overlap on one logical request.
3. **Joint reasoning/runtime co-design:** request-level reasoning allocation plus phase-level scheduling, only if the integrated policy beats the best independently tuned composition.

Papers A and B may proceed independently. Paper C is optional and must demonstrate an interaction benefit. Novelty is provisional until the closest work has been reproduced or explicitly bounded. LOTUS, LLoCoT, PaPaSpec, SpecStream and VIA-SD are now part of the mandatory prior-art review.

The primary metric is quality-constrained successful tasks per unit time/energy. Token speed, visible CoT tokens, loop passes, draft acceptance, GPU utilization and session aggregate throughput are supporting metrics. Do not multiply component speedup claims. Every paper claim must map to raw, reproducible evidence.

New atomic groups W and PUB in the task register manage the cooperative-scheduling and publication tracks. Existing R1–R37 remain unchanged.


## 13. Domain specialization without model-per-domain deployments

Use a shared base plus a versioned adapter portfolio and logical request router as the default Qwen4 specialization strategy. A code, security, mathematics or multilingual profile should normally resolve to one resident Qwen4 base plus one compatible adapter, not a separate full 35B checkpoint and deployment for each label.

The initial routing unit is a request. Route exact deterministic operations through OpenCodifier where proven; otherwise classify the task, select one hash-pinned adapter profile when confidence and compatibility pass, and fall back to the base/general profile when uncertain. For mixed work, prefer outer-agent decomposition into independently verifiable subrequests over stacking arbitrary adapters in one generation.

Do not assume a runtime router is worth its complexity. Begin with base-only and one jointly trained multi-domain LoRA; that is the simplest specialized path because it needs no domain classifier. Add a small specialist portfolio only if specialists materially outperform the joint adapter. First expose explicit logical aliases; use a cheap deterministic/rule/classifier router only if its selection cost and route errors are smaller than the saved retries/task time. For mixed tasks, test outer-agent decomposition before composing several adapters inside one generation. PEFT merge methods are offline candidates; retain source adapters and measure rank growth and interference. MoLoRA/LD-MoLE per-token routing is research-only until the simple stages lose.

The first reuse-first candidates are the Qwen4 multilingual-fix adapter and the official Qwen4 TRL cyber-defense recipe documented in [the adapter portfolio research](../research/2026-12-domain-specialized-lora-routing.md). They are unverified candidates, not current llm.asm support. Audit exact revisions, base lineage, tensor targets, hashes, data/code/weight licenses and evaluation leakage before use.

The detailed plan and atomic tasks are:
- [Adapter portfolio and logical routing plan](2026-12-adapter-portfolio-and-router.md)
- [Domain-specialized LoRA portfolios and logical routing](../research/2026-12-domain-specialized-lora-routing.md)
- [AD task group](2026-12-atomic-task-register.md#phase-ad--domain-specialized-adapters-portfolio-management-and-logical-routing)

The base/adapter composition is part of the effective model identity. Include adapter IDs, hashes, scale/order, tokenizer, quantization, pruning and recurrence profile in compatibility, KV and drafter keys. Do not reuse KV across different effective targets without proof. For speculation, first measure one base-trained shared drafter across adapters, then a profile-conditioned shared drafter, then small adapter-specific heads only for profiles with poor acceptance; separate full drafters are last-resort. The target verifies all proposals exactly. Begin with immutable allow-listed artifacts and request-boundary selection; no mid-generation switch.

The intended progression is reuse → reproduce → train one justified specialist → compare joint adapter vs portfolio → shadow-route → enable request-boundary aliases → investigate advanced composition only when it beats simple routing. Success is quality-constrained completed tasks per unit wall time, with general/OOD regression, TTFT, committed decode speed, memory and adapter overhead reported. “No speed loss” is an acceptance target to test, not an assumption.


## 14. Quantization and MoE sensitivity

Use tensor-role and layer-sensitivity allocation before inventing a quantizer. Compare APEX-style MoE precision assignment, GPTQ/AWQ/AutoRound calibration and RCO-style exact bit-budget allocation at matched bpw and held-out task quality. Preserve shared experts and always-active components at higher precision until measured sensitivity supports reducing them. Test CAT-Q/RoleQ on smaller models before committing to an extreme-low-bit Qwen4 format. See the quantization review and QX-18..QX-24 tasks.

## 15. Domain-adapter training and reinforcement learning

Reuse public adapters and training recipes before training from scratch. Use SFT/QLoRA for a measured domain gap; add DPO or verifiable-reward GRPO only when the data/reward type justifies it. Compare DAPO/Dr.GRPO/GSPO against an observed baseline failure mode. APEX's off-policy/on-policy gate is a research candidate for filtering public examples and VIVERE traces before RL. Keep reward components and verifiers explicit; select checkpoints using held-out task quality and successful-task cost, not training reward. See RL-01..RL-10.

## 16. LiteRT and LiteRT-LM as external runtime references

Study dynamic LoRA slots, active-expert execution, prefill/decode expert residency, disk cache, fused hybrid operators, TensorBuffer zero-copy and async/event contracts. Treat LiteRT as an external comparator and design reference, not a core dependency. LiteRT-LM's FunctionGemma 270M notebook is proof of a shared-base dynamic-LoRA concept, not evidence that arbitrary Qwen4 PEFT adapters can be loaded dynamically. Benchmark one smaller supported model first; Qwen4 35B published GPU memory requirements exceed the 16 GB RTX 5060 Ti. The exact Snapdragon 6 Gen 3 phone is not on the current published Qualcomm HTP list. See LT-01..LT-10.
