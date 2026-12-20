# Qwen4-35B-A3B integration plan

**Status:** Planning document. No Qwen4 inference runtime exists in llm.asm. This plan synthesizes research into an actionable roadmap tied to existing task IDs.

**Date:** 2026-12-20

## Executive summary

Qwen4-35B-A3B is the user-selected primary target model. The ISTA-DASLab GSQ-RCO IQ3_XXS checkpoint, BF16 n-gram sidecar, and Pi-Agent v2 adapter are staged on T5500 with verified hashes. Upstream llama.cpp has completed bounded CPU and GPU1 smoke tests; llm.asm has no Qwen4 loader, forward pass, or kernel support.

The model uses a 40-layer hybrid architecture (Gated DeltaNet + Qwen Sparse Attention), 256 routed MoE experts with top-8 selection, four HyperConnection residual streams, a large per-layer n-gram/PLE table, and optional MTP weights. Community artifacts include recurrent-loop adapters (8-layer Halofx, 16-layer sliderforthewin), sensitivity-aware quantization (RCO), and domain-specialized LoRA portfolios.

This plan ties the research into the existing atomic task register (Phases Q, I, QX, AD, X, S, A, C, W, RL, LT, M, D, E, L, P0, P1, P2) and identifies the critical path to a validated Qwen4 runtime.

## Current state

### Validated artifacts

- **ISTA GSQ-RCO IQ3_XXS:** 15.5 GB model + 41 GB BF16 n-gram sidecar, SHA-256 verified, staged at `/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/` on T5500.
- **Pi-Agent v2 adapter:** 88.7 MB LoRA, SHA-256 verified, same directory.
- **Upstream llama.cpp baselines:** CPU 2.52 tok/s decode (6 threads), GPU1 73.88 tok/s warm decode (32 layers offloaded), MTP-patched checkpoint functional.

### Blockers

- **P0.7 power qualification:** T5500 GPU1 sampled 155–188 W against a configured 150 W cap; physical PSU/carrier/wiring evidence remains unresolved. Sustained and dual-GPU tests are gated.
- **No llm.asm Qwen4 path:** The current loader, tokenizer, RoPE, and forward pass are Qwen3-specific. No Qwen4 GGUF parser, MoE router, GDN state, QSA indexer, PLE lookup, or HyperConnection mixer exists.
- **Hardware change:** The Fedora host (i5-13600K, RTX 5060 Ti) is now Debian 13 on Ryzen 7 5700U with no GPU. P4.5b CPU tuning is blocked.

### Research completeness

The research is comprehensive across 5 docs:
- [Qwen4 model target](../research/2026-12-05-qwen4-model-target.md) — architecture, artifacts, upstream baselines.
- [Recurrent-depth adaptation](../research/2026-12-recurrent-depth-qwen4.md) — loop adapters, state ownership, training recipes.
- [RCO quantization and loop adapter review](../research/2026-12-qwen4-rco-quantization-and-loop-adapter-review.md) — sensitivity-aware quantization, Halofx 8-layer loop, DFlash2.
- [Model architecture landscape](../research/2026-12-model-architecture-landscape.md) — Qwen4, LFM2.5, Inkling comparison.
- [Quantization research](../research/2026-12-quantization-apex-gptq-ternary-review.md) — APEX, GPTQ, RCO, ternary methods.

The atomic task register has a full task breakdown (Phase Q: Q-01..Q-20, Phase I: I-01..I-21, Phase QX: QX-01..QX-24, Phase AD, Phase X, Phase S, Phase A, Phase C, Phase W, Phase RL, Phase LT). This plan synthesizes those tasks into an actionable roadmap.

## Integration phases

### Phase 1: Foundation (P0, P1, P2)

**Goal:** Establish the baseline, artifact contracts, and GGUF/quantization foundation.

**Critical path:**
1. **P0.7 power qualification** — Resolve the T5500 GPU1 power discrepancy. Physical PSU/carrier/wiring evidence must pass safety review before sustained GPU tests.
2. **P1.01–P1.07 artifact contracts** — Define immutable model manifest, tokenizer/chat-template fields, tensor descriptor schema, architecture capability descriptor, cache/state ownership interface, backend dispatch/fallback contract, and artifact compatibility validator.
3. **P2.01–P2.09 GGUF foundation** — Read GGUF spec, inventory target files, implement header/metadata parser, tensor directory/offset/alignment validation, per-tensor quant type registry, trusted CPU dequant reference, GPU quant kernel behind feature gate, model artifact loader, and direct mmap vs normalized container decision.

**Acceptance:**
- P0.7 evidence passes safety review.
- Artifact contracts reject mismatched model/tokenizer/quant fixtures.
- GGUF parser handles malformed files safely; dequant reference matches llama.cpp parity.

**Dependencies:** None. Start immediately.

### Phase 2: Qwen4 architecture (Q)

**Goal:** Map and reproduce the Qwen4 architecture with reference engines.

**Critical path:**
1. **Q-01–Q-06 architecture mapping** — Freeze model card/config/tokenizer/checkpoint revision, extract tensor inventory including Engram and MTP, map Gated DeltaNet state and reference forward path, map QSA/indexer and attention path, map MoE router/top-k/shared expert behavior, map Engram hash/index/projections/gates/lookup semantics.
2. **Q-07 reference reproduction** — Reproduce Qwen4 text-only logits with reference engine (llama.cpp or equivalent).
3. **Q-08–Q-20 Engram/PLE** — Inventory official Engram artifacts, load native Engram sidecar, compare precision variants, implement mmap/host-resident prototype, bounded GPU hot-row cache, asynchronous prefetch policy, multi-process read-only backing store, multi-GPU per-device cache, capacity-reduction simulator, learned row remap/distillation, mixed precision by frequency/importance, artifact manifest/compatibility validator, domain-specific table experiment.

**Acceptance:**
- Reference logits match within tolerance.
- Engram sidecar loads without changing base weights.
- Host-resident PLE prototype shows measurable lookup latency and cache hit-rate.

**Dependencies:** Phase 1 artifact contracts.

### Phase 3: Recurrent-depth adaptation (I)

**Goal:** Validate loop adapters and recurrent-depth profiles.

**Critical path:**
1. **I-01–I-06 loop adapter audit** — Audit public Qwen4 looped checkpoints (Halofx 8-layer, sliderforthewin 16-layer), freeze base/tokenizer/looped checkpoint manifests, reproduce native and looped reference baselines at T=0/1/2/3, trace prelude/core/coda and state ownership per pass, define loop-sidecar and effective-target manifest contract, reproduce training-free damped-loop baseline.
2. **I-07–I-14 depth profiles** — Benchmark external reasoning vs internal T=1/2/3 vs hybrid, audit or train harness/task LoRA, train or validate loop adapter against harness-specialized effective target, train/evaluate T=4 profile explicitly, test T=5 only if T=4 has justified gain, calibrate minimum-depth task router, define safe per-request loop-count API/profile mapping, investigate chunk-boundary depth changes and cache/state migration.
3. **I-15–I-21 alternative loop adapters** — Compare Halofx 8-layer and sliderforthewin 16-layer loop architectures, define per-pass GDN/QSA KV/indexer-cache ownership, reproduce Halofx stock/T=2/T=3 pilot, train and compare distinct T=2 and T=3 adapter profiles, test state isolation/cancellation/rollback/prefix cache/batched sessions, ablate rank/carry/mixer placement/exit gate, integrate speculation only after loop-cache contract is proven.

**Acceptance:**
- Loop adapters reproduce reference logits at T=0/1/2/3.
- Per-pass state ownership prevents cross-pass leakage.
- Depth profiles show quality/latency trade-offs on held-out tasks.

**Dependencies:** Phase 2 architecture mapping.

### Phase 4: Sensitivity-aware quantization (QX)

**Goal:** Implement mixed-bit quantization and expert pruning.

**Critical path:**
1. **QX-01–QX-08 RCO methodology** — Audit Radiance .rad container/recipe/per-tensor quant contracts, build calibration harness for per-layer/per-expert Gram/Hessian sensitivity, compare uniform and sensitivity-aware mixed-bit quantization at equal bpw, prototype bit-budget allocation using knapsack/DP, evaluate FWHT/rotated quantization on selected matrix families, define mixed-precision artifact manifest and decoder dispatch contract, prototype host-resident PLE with sparse-row batching and prefetch, evaluate target-matched quantized DFlash2 drafter.
2. **QX-09–QX-17 expert pruning** — Retrieve and audit exact Mubit CodeSec-REAP card/config/file manifest, reproduce baseline REAP on supported MoE reference, add domain-stratified calibration and per-task saliency reports, compare REAP/HOPE/RAZOR at matched 25% sparsity, evaluate CodeSec-Pairs and defensive code-security task mix, compare global/domain-weighted/separate CodeSec expert profiles, combine expert pruning with RCO-style mixed-bit quantization, evaluate pruned target + loop adapter and pruned target + DFlash2, measure pruning memory savings against KV/context/worker headroom.
3. **QX-18–QX-24 APEX/GPTQ allocation** — Build APEX-style MoE tensor-role and layer-sensitivity report, compare GPTQ/GPTQModel activation-order and group-aware variants against AWQ/AutoRound at matched bpw, implement offline RCO-style bit-budget allocator over measured tensor distortion curves, reproduce CAT-Q and RoleQ on small compatible model, audit TRQ and resolve exact intended TRIQ source, inspect LiteRT Quantizer algorithm registry, compare MoE-APEX adaptive precision expert offload with exact-prefetch APEX and existing residency policies.

**Acceptance:**
- Mixed-bit quantization improves held-out KL/top-1/PPL at equal bpw.
- Expert pruning reduces memory without unacceptable quality regression.
- Host-resident PLE shows measurable bandwidth/latency improvement.

**Dependencies:** Phase 2 architecture mapping, Phase 3 loop adapters (for pruned target + loop evaluation).

### Phase 5: Domain-specialized adapters (AD)

**Goal:** Build adapter portfolio and logical routing.

**Critical path:**
1. **AD-01–AD-09 adapter portfolio** — Inventory public Qwen4-compatible HF adapters/domain checkpoints/datasets/recipes/implementations, define immutable adapter manifest and compatibility validator, define domain/OOD evaluation and quality-cost benchmark protocol, reproduce small public Qwen4 adapter (initial candidate: multilingual-fix), audit and reproduce official Qwen4 TRL cyber-defense recipe or smaller public specialist recipe, rank initial adapter domains using actual task/failure distribution, select/reuse first domain specialist (train SFT/QLoRA or verifiable-reward adapter only if public artifacts insufficient), build shadow request-level router with heuristic and lightweight classifier baselines, extend S-10 selection into typed logical domain-profile aliases and request policy metadata.

**Acceptance:**
- Adapter manifest rejects mismatched base/tokenizer/target modules.
- Domain evaluation protocol shows quality margins and latency budgets.
- Router shows calibrated route decisions and false-specialist rate.

**Dependencies:** Phase 2 architecture mapping, Phase 4 quantization (for adapter compatibility).

### Phase 6: Speculative decoding (X, S)

**Goal:** Implement target-aligned drafting and speculation.

**Critical path:**
1. **X-01–X-14 adapter-aligned speculation** — Define target/drafter compatibility manifest, add target-aligned per-token feature/logit capture, train generic draft baseline from unadapted Qwen4, train aligned drafter from harness-adapted effective target, train aligned drafter from loop-adapted target at fixed T, sweep draft lengths 1..12 for every selected target profile, compare CE/KL baseline with EAL and sampling-overlap objectives, define common proposal/refinement/selection/verification/scheduler interfaces, integrate one compatible DFlash2 path behind feature gate, evaluate EAGLE-3/native MTP/DSpark/XPress independently, evaluate n-gram/prompt lookup as no-weight proposal source, prototype runtime candidate fusion/tree verification, evaluate loop-depth-conditioned shared drafter vs separate per-T drafters, add target-aligned drafter profile routing.
2. **S-01–S-16 serving and agent specialization** — Audit current llama.cpp DFlash2/DSpark/MTP implementation, validate draft-target/tokenizer compatibility, implement simple exact greedy verifier, implement correct sampling acceptance/residual path, add per-position acceptance and cost telemetry, benchmark MTP vs DFlash2 vs DSpark vs n-gram, implement adaptive draft depth policy, capture VIVERE/agent traces for Pi-LoRA training, train/evaluate request-level Pi-LoRA adapter, add request-boundary adapter selection, audit existing API admission/session semantics, implement default single-request FIFO admission, implement cooperative work graph prototype, tune cooperative workers/streams independently, add optional multi-session scheduler, integrate optional Amortyx routing contract.
3. **X-15–X-19 speculation across adapter profiles** — Build base-only and adapter-effective-target speculative baseline matrix, measure one base-trained shared drafter across multiple adapter targets, train shared drafter conditioned on adapter/profile identity, evaluate small profile-specific drafter head/LoRA update only for underperforming profiles, compare APEX-style online selection among shared drafter/n-gram/no speculation with adaptive draft depth.

**Acceptance:**
- Exact verifier produces bit-identical target-only output.
- Draft lengths show measurable acceptance and committed tok/s improvement.
- Adapter profiles route correctly with calibrated confidence.

**Dependencies:** Phase 3 loop adapters, Phase 5 domain adapters.

### Phase 7: Adaptive inference controller (A)

**Goal:** Implement request-level routing and retrieval.

**Critical path:**
1. **A-01–A-10 controller and routing** — Define versioned AIC decision/result schema and policy trace, audit OpenCodifier rules/deterministic operations/false-positive behavior, run OpenCodifier in shadow mode against target execution, implement exact cache/schema/arithmetic/tool-routing benchmark harness, train/calibrate low-cost task complexity classifier and heuristic baseline, route to minimum validated loop depth and compatible drafter, add verifier-driven escalation at request boundaries, benchmark metadata/BM25/IVF/HNSW/DiskANN against exact search for VIVERE store, keep native Engram direct row addressing separate from semantic vector search, add privacy-safe controller telemetry and offline policy calibration.

**Acceptance:**
- Controller shows calibrated complexity predictions and false-simple rate.
- Routing beats fixed high-depth policy on held-out quality floor.
- Telemetry is privacy-safe and replayable.

**Dependencies:** Phase 3 loop adapters, Phase 6 speculation.

### Phase 8: Compact latent reasoning (C)

**Goal:** Optimize internal representation of reasoning.

**Critical path:**
1. **C-01–C-09 compact latent methods** — Audit Coconut/CoLaR/Latent Thought Flow/SPOT/DLR papers/code/artifacts, build verbose CoT/Caveman-like compressed text/typed-state baselines, reproduce one open compact-latent method on small compatible model, inspect Qwen4 loop sidecar workspace as latent computation substrate, prototype fixed-size or low-rank compact workspace for looped Qwen4, prototype variable-rate latent compression or learned pause/code tokens, add compact typed intermediate state for selected math/code/tool tasks, add causal latent-use interventions (delete/zero/shuffle/replace), train compact reasoning with task correctness/teacher alignment/measured compute penalty.

**Acceptance:**
- Compact workspace shows memory/bandwidth improvement without quality regression.
- Latent-use interventions show causal contribution to successful outputs.
- Compact reasoning reduces successful-task latency without hidden regression.

**Dependencies:** Phase 3 loop adapters.

### Phase 9: Cooperative scheduling (W)

**Goal:** Validate single-stream inference scheduling and throughput.

**Critical path:**
1. **W-01–W-14 scheduling research** — Complete prior-art/novelty matrix for single-stream inference scheduling/PaPaSpec/SpecStream/MoE/operator parallelism, freeze per-machine topology and resource manifests, define performance taxonomy and preregister hypotheses, instrument serial per-phase/per-operator critical-path trace, annotate execution dependency graph and state ownership, sweep host CPU thread counts and affinity independently, sweep cooperative work width and GPU stream/transfer overlap independently, compare independent MoE expert branches with grouped expert execution, prototype dependency-aware cooperative scheduler behind feature gate, prototype phase-aware elastic WorkerPolicy, add target-priority scheduling for compatible draft/verify/transfer overlap, integrate request-level T/K/R and speculation plans with phase-level resource schedule, run quality-matched single-request benchmark matrix, evaluate hardware transfer on DEVONE and dual-V100 server separately.

**Acceptance:**
- Cooperative scheduler shows serial-equivalent committed output.
- Phase-aware WorkerPolicy beats or matches best static profile without regressions.
- Benchmark matrix shows correctness/quality and committed tok/s.

**Dependencies:** Phase 6 speculation, Phase 7 controller.

### Phase 10: Domain-adapter training (RL)

**Goal:** Train and evaluate domain specialists.

**Critical path:**
1. **RL-01–RL-09 domain training** — Freeze one prioritized domain task suite/base baseline/verifier/general-OOD regression set, audit public domain datasets/adapters/training recipes for provenance/license/leakage, reproduce best compatible public adapter or official Qwen4 domain recipe on reference stack, compare SFT/QLoRA target-module/rank/data choices for one justified domain gap, implement typed verifiers and decomposed reward components for one domain, reproduce small GRPO LoRA run using domain verifier, compare DPO/PPO/GRPO selection where dataset and reward conditions justify them, compare DAPO/Dr.GRPO/GSPO only against observed GRPO failure modes, prototype APEX off-policy/on-policy distribution-alignment gate for external examples.

**Acceptance:**
- Domain training shows held-out task improvement and OOD regression bounds.
- Verifiers show precision/recall and reward-hacking fixtures.
- Training manifests are reproducible.

**Dependencies:** Phase 5 domain adapters.

### Phase 11: LiteRT comparison (LT)

**Goal:** Audit LiteRT/LiteRT-LM as reference runtime.

**Critical path:**
1. **LT-01–LT-09 LiteRT audit** — Pin LiteRT/LiteRT-LM commits/release versions/model bundle/license requirements, trace LiteRT-LM MoE active-expert dispatch/prefill-decode weight sharing/disk cache, trace fused hybrid-model GPU kernels for Qwen3.5/LFM2.5, trace dynamic LoRA export/reserved signatures/per-conversation config/adapter buffer contract, trace MTP draft/verifier flow and all exactness/lenience constraints, inspect CompiledModel/TensorBuffer/RunAsync/events-fences/backend-compiler plugins, benchmark smaller supported LiteRT-LM model on DEVONE against existing runtime, test LiteRT CPU/GPU delegates on exact Android handset and verify SoC/NPU support, prototype one measured LiteRT-inspired idea in separate llm.asm feature gate.

**Acceptance:**
- LiteRT audit shows exact algorithm modules/supported ops-formats/algorithm contract.
- Benchmark shows TTFT/prefill-decode/memory/startup/power/exactness.
- Prototype shows exact parity plus isolated end-to-end improvement.

**Dependencies:** Phase 1 artifact contracts.

### Phase 12: Memory and multi-GPU (M)

**Goal:** Implement memory budget, expert residency, and multi-GPU execution.

**Critical path:**
1. **M-01–M-11 memory and distribution** — Define unified memory budget model, implement bounded expert residency and eviction, implement prefetch telemetry and policy, build ARM64 CPU dispatch prototype, build Android small-model package, measure exact SM6475 QNN/Vulkan operator coverage, benchmark phone thermal/sustained throughput, add same-node multi-GPU execution, add request-level multi-node distribution, prototype cross-node model/expert parallelism, prototype remote Engram cache replication.

**Acceptance:**
- Memory budget matches observed allocations.
- Expert residency shows no stale expert/output drift.
- Multi-GPU execution shows net speed/memory benefit.

**Dependencies:** Phase 2 architecture mapping, Phase 4 quantization.

### Phase 13: Documentation and packaging (D)

**Goal:** Document features, profiles, and release.

**Critical path:**
1. **D-01–D-07 documentation** — Define model support badge/compatibility matrix, define Speed/Balanced/Quality/Compact profiles, build reproducible benchmark CLI/output schema, add model/Engram artifact manager, add one-command local server profile, add OMP/Pi harness integration bundle, update docs/examples/release notes.

**Acceptance:**
- Compatibility matrix generated from tested manifests.
- Profiles have hardware/quality limits.
- Docs match code and test output.

**Dependencies:** All previous phases.

### Phase 14: VIVERE and knowledge transfer (E)

**Goal:** Implement knowledge overlays and distillation.

**Critical path:**
1. **E-01–E-09 VIVERE integration** — Audit VIVERE current extraction schema and pipeline, define versioned claim/evidence export schema, add provenance/license/privacy validation, create Qwen3.8 teacher knowledge-probe dataset, create Qwen4 target-aligned teacher signals, train Qwen4-compatible Engram distillation prototype, compare native vs VIVERE vs Qwen3.8 teacher vs combined, prototype domain-specific auxiliary table, add incremental update/supersession research.

**Acceptance:**
- Export schema rejects unsafe/unlicensed records.
- Distillation prototype shows training manifest/checkpoint.
- Comparison shows held-out accuracy and regression report.

**Dependencies:** Phase 2 architecture mapping.

### Phase 15: LFM2.5 edge track (L)

**Goal:** Validate LFM2.5 performance and edge deployment.

**Critical path:**
1. **L-01–L-16 LFM2.5 track** — Freeze LFM2.5 HF/GGUF revisions/tokenizer/sampling config, inventory all LFM2.5 tensors/quant types/file sizes, map short-convolution state and update equations, map GQA blocks/KV layout/RoPE behavior, map MoE top-4 routing and expert tensor layout, reproduce official Q8_0/Q4_K_M/QAD Q4_0 baselines in llama.cpp, add LFM tokenizer/template/sampling compatibility tests, build CPU reference forward for one LFM block, implement first GPU short-convolution kernel, implement GQA attention path, implement grouped MoE expert execution, integrate text-only target path, profile quantization and memory placement, optimize decode path for single stream, evaluate draft methods supported by reference stack, evaluate small LFM2.5 model on ARM CPU.

**Acceptance:**
- LFM2.5 baselines reproduce with logs/hashes/PPL/task results.
- CPU reference forward shows layer parity.
- ARM CPU benchmark shows device benchmark and quality.

**Dependencies:** Phase 1 artifact contracts.

## Critical path recommendation

**Start with Phase 1 (Foundation) immediately.** P0.7 power qualification is the primary blocker for sustained GPU tests. Artifact contracts (P1) and GGUF foundation (P2) are hardware-free and can proceed in parallel.

**Phase 2 (Qwen4 architecture) is the next critical step.** Without architecture mapping, no downstream work can proceed. Q-01–Q-07 are prerequisite for all Qwen4-specific tasks.

**Phases 3–15 can proceed in parallel after Phase 2**, subject to dependencies listed above. The atomic task register owns the detailed task breakdown; this plan provides the strategic roadmap.

## Next atomic task

**P0.7 — T5500 V100 platform and power qualification.** Resolve the GPU1 power discrepancy (155–188 W sampled vs 150 W configured). Physical PSU/carrier/wiring evidence must pass safety review before sustained GPU tests. Bounded single-GPU1 tests remain user-authorized under the existing cap.

**Parallel hardware-free work:**
- **P1.01–P1.07** — Define artifact contracts (model manifest, tokenizer fields, tensor descriptor, architecture capability, cache/state ownership, backend dispatch, compatibility validator).
- **P2.01–P2.09** — Implement GGUF foundation (spec reading, file inventory, header/metadata parser, tensor validation, quant type registry, dequant reference, GPU kernel, artifact loader, container decision).

## Evidence and validation

All claims in this plan are tied to:
- Research docs in `docs/research/`.
- Atomic task register in `docs/planning/2026-12-atomic-task-register.md`.
- Phase checklists in `docs/tasks/`.
- Evidence artifacts in `docs/history/evidence/`.

No Qwen4 inference runtime exists. This plan is a roadmap, not a completion report.
