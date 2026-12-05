# Planning: Parallel Chat Architecture — cooperative single-session inference

**Date:** 2026-12-03  
**Repository:** [aliasfoxkde/llm.asm](https://github.com/aliasfoxkde/llm.asm)  
**Branch:** `planning/inkling-dflash2-rtx5060ti`  
**Status:** Proposed architecture and execution plan. Implement only after repository inspection and baseline capture.

## 1. Objective and product definition

Deliver a turnkey local inference server that works out of the box, exposes an OpenAI-compatible API, and optimizes the backend automatically.

**Primary optimization objective:** maximize exact, committed target-model tokens per second for **one logical generation stream**, using multiple cooperating CPU/GPU workers where dependency-safe. There is one target-model state/KV lineage and one ordered token-commit stream; workers partition execution, they do not produce independent chat continuations.

**Default product behavior:**
- One logical generation request; additional independent requests queue.
- Cooperative execution is enabled by default when measured/validated; serial mode remains the reference/fallback.
- CPU worker count, cooperative task width, GPU streams and independent request concurrency are separate settings.
- GPU kernels remain fully parallel; this is not single-threaded execution.
- Backend chooses supported kernels, cache format, and speculative strategy based on validated capability.
- Existing `/v1/chat/completions` and `/v1/responses` API behavior is preserved.
- A documented one-command launch starts the server and provides health/readiness checks.

**Optional scaling behavior:** multiple simultaneous generation sessions with continuous batching or another measured scheduler. This is a separate performance mode with separate acceptance criteria. It must not regress default single-session performance.

## 2. Non-goals and terminology

Do not conflate:
- cooperative workers executing one logical request;
- CPU host/intra-op thread count;
- GPU kernel/stream parallelism;
- concurrent user/session count;
- speculative tokens per draft block;
- accepted/committed tokens per verification;
- aggregate output tokens/sec;
- per-session output tokens/sec.

Do not promise linear scaling from N cooperative workers, N independent sessions, or M accepted draft tokens. Worker count is not a direct throughput multiplier; it must expose additional dependency-safe work and stay within shared compute/memory limits.

Do not make llm.asm depend on RTK, VIVERE, or OpenCodifier at compile time. Integrate through optional executables, versioned files, or local APIs.

Do not build every speculative method at once. Establish a measured DFlash2 baseline, then add replaceable drafter/verifier backends.

## 3. Target architecture

```text
                CLI / OpenAI-compatible API
             /v1/chat/completions  /v1/responses
                            |
             admission, queue, session lifecycle
             default = one logical request / one token stream
                            |
                 request/context preprocessing
           tokenizer, safe compaction, prefix reuse
                            |
                request classification (optional)
              OpenCodifier/JEV prior + confidence
                            |
                execution plan / policy selector
      cooperative workers | CPU threads | GPU streams | speculator | cache
                            |
             +--------------+------------------+
             |                                 |
       TARGET EXECUTOR                  SPECULATION SUBSYSTEM
       frozen target model              adapter/drafter router
       GPU PTX kernels                  DFlash2 baseline
       target KV/cache                  DSpark / custom drafters
       hidden-state tap                 optional LoRA adapters
             |                                 |
             +---------------+-----------------+
                             |
                  VERIFICATION SUBSYSTEM
             block / tree / exact target verify
           optional preliminary screening (never commits)
                             |
                   committed target tokens
                             |
                response stream + telemetry
                             |
                   benchmark / trace store
                             |
                offline improvement pipeline
                    VIVERE capture/export
                    speculator LoRA training
                    Temper search / replay
```

### Cooperative execution contract

All workers contribute to one dependency graph and one authoritative target state. Partition safe tensor tiles, attention blocks, independent expert branches, quant/dequant and staging work. Use deterministic barriers/reductions. A worker cannot independently commit generated text. Speculative candidate paths remain provisional until exact target verification commits the valid prefix. Preserve a serial reference path for parity and benchmarking.

### Replaceable interfaces

Define small contracts before implementation:
- `TargetExecutor`: target forward, logits, selected hidden-state taps, authoritative KV operations.
- `Drafter`: propose candidate block/tree from target context/features.
- `AdapterRouter`: select a request-level adapter/profile and return confidence/reason.
- `Verifier`: exact greedy acceptance or mathematically correct sampling verification/correction.
- `SpeculationController`: choose draft length/tree budget from measured cost and context features.
- `ContextPolicy`: deterministic, reversible tool/context compaction.
- `WorkGraph`: dependency-aware operator/expert tasks for one logical request, with serial reference and cooperative execution backends.
- `WorkerPolicy`: choose cooperating workers, CPU thread pool and eligible GPU streams from hardware/model profiles.
- `Scheduler`: admission/queue for logical requests and optional multi-session batching. It is not the cooperative worker scheduler.
- `TelemetrySink`: per-request, per-round metrics and trace export.

Do not over-generalize these interfaces until the first DFlash2 path works. Use a small number of explicit structs and stable versioned metadata.

## 4. CLI, runtime profile and API

The exact option names must be reconciled with the current NASM/Python server and CLI conventions; do not introduce duplicate flags.

Proposed simple launch:

```bash
llm-serve --model models/inkling-target.gguf
```

Proposed advanced controls:

```text
--execution-mode cooperative|serial  # one logical token stream; cooperative by default
--workers auto|N                       # dependency-safe internal workers for one request
--cpu-threads auto|N                   # host/intra-op CPU thread pool
--gpu-streams auto|N                   # only when supported and measured
--max-concurrent-sessions 1            # independent requests; default one
--scheduler fifo|continuous            # only relevant when sessions > 1
--device-plan auto|gpu|hybrid     # hybrid only when measured and supported
--speculation auto|off|dflash2    # resolve only to installed/compatible speculators
--context-policy safe|off         # conservative deterministic tool/context compaction
--config path/to/llm.toml         # reproducible deployment profile
```

Keep the normal user interface small. Advanced configuration belongs in a config file and telemetry, not dozens of undocumented knobs.

API:
- Preserve `POST /v1/chat/completions` and `POST /v1/responses`.
- Preserve `GET /v1/models` and `GET /health`.
- Add standardized readiness/liveness status.
- Add `GET /metrics` for request, queue, token, latency, cache, and speculation metrics (optional bind).
- Add `GET /v1/runtime` for active non-secret runtime configuration and supported capabilities.
- Add request IDs, cancellation, queue reporting and safe session cleanup.
- Bind to loopback by default; remote serving requires explicit bind and authentication.

Out-of-box release gate: install/build, one launch command, successful health check, and successful OpenAI-compatible request with one active session and automatic backend defaults.

## 5. Session and scheduling modes

### Default cooperative single-session mode

- One logical generation request, one canonical ordered output stream and one target KV/cache lineage. FIFO-queue additional requests.
- Use cooperating workers internally when the backend can expose independent tasks; retain deterministic serial execution as a fallback/reference.
- Partition tensor tiles, attention blocks, MoE expert branches, quant/dequant, prefetch and host-side work according to the model dependency graph.
- Synchronize with explicit barriers and deterministic reductions. The verifier/commit stage alone advances authoritative output state.
- Sweep workers at 1/2/4/8/12/16/24/32/40/48 where supported; select defaults from measured end-to-end performance, not CPU core count alone.
- Optimize committed tokens per wall-clock time and p50/p95 inter-token latency. More workers may reduce speed when synchronization or memory contention dominates.

### Optional multi-session mode

- User explicitly sets `max_concurrent_sessions=N`; these are independent logical requests, not the worker count inside one request.
- Use continuous batching only when supported and measured.
- Report aggregate and per-session tok/s, queue time, TTFT, p50/p95 inter-token latency, fairness and VRAM.
- Add scheduler limits based on cache capacity, workspace, draft buffers and target memory.
- Backpressure and queue requests safely; do not OOM by admitting all sessions.
- Benchmark N = 1, 2, 4, 8, 16 where capacity allows. Do not assume N=16 fits or scales.

### Heterogeneous CPU/GPU work

First parallelize independent work that does not steal resources from target execution:
- CPU: HTTP, tokenizer, request validation, tool-result compaction, routing, serialization, disk snapshots and telemetry.
- GPU: target forward/verification and drafter kernels.
- Overlap independent draft and verify work only when algorithm dependencies permit (PaPaSpec is a research target).
- Consider CPU expert staging/offload only if memory pressure requires it and transfer latency is hidden. Do not assume CPU offload increases single-stream decode speed.
- Keep one exclusive GPU lock for benchmark/training jobs; production server scheduling is a separate concern.

## 6. Throughput hypothesis and realistic goals

Use two external references with their limitations stated. The H200/SGLang Inco DFlash2 card reports 2.03–2.77× on single-request workloads. More importantly, the Pi-adapted Inkling GGUF card reports a direct RTX 5060 Ti 16 GB llama.cpp result on five Terminal-Bench prompts: target-only 58.4 tok/s, DSpark 84.9 tok/s, and DFlash2 87.9 tok/s (1.51×); DFlash2 reported 40.7% acceptance / about 2.85 accepted tokens per round. This is a valuable hardware/model-quant reference, not an llm.asm result or a broad workload guarantee.

For the owner's 50 tok/s target-only hypothesis:
- A cooperative worker scaling target (e.g. 16 workers, 50% efficiency) may imply 400 tok/s for one logical stream arithmetically; it is not a prediction. Prove the available dependency-safe parallel work and shared-resource headroom first.
- The Pi-adapted DFlash2 1.51× result is a benchmark to reproduce, not a multiplier to assume on top of cooperative gains.
- Accepted tokens per verification round are not a direct speedup multiplier.
- Context compaction primarily reduces input/prefill/TTFT/KV cost; it can improve long-context decode indirectly but does not multiply decode tok/s by its token reduction percentage.
- 2,000+ tok/s for one logical stream is aspirational and currently unsubstantiated. Keep it out of acceptance criteria until measured on the declared target model, quantization, context and runtime.

Record separate metrics:
`cooperative_single_stream_tok_s = committed output tokens / one request wall time`
`multi_session_aggregate_tok_s = committed output tokens across independent requests / shared wall time`

Also record worker count, CPU threads, GPU streams, committed tokens/round, p50/p95 inter-token latency, queue time and VRAM. Never label speculative candidate tokens as committed output.

## 7. Context efficiency / RTK-compatible direction

Study [rtk-ai/rtk](https://github.com/rtk-ai/rtk) as an optional reference/integration:
- Rust CLI filters common command outputs before they enter an agent context.
- Pipelines can extend selected file/tool reads and provider API traffic.
- RTK Proxy is a separate binary and carries BUSL-1.1 terms; the engine also has separate license constraints. RTK offers an Apache-2.0 OSS edition without the full pipeline engine. Verify exact distribution and license before reuse.

Build a native `ContextPolicy` with `off` and conservative `safe` modes first. Compact only recognized structured tool outputs (successful tests, Git status/diff/log, compiler/linter output, progress logs, duplicate lines, ANSI redraws). Preserve unique errors, source paths/line numbers, code, commands, IDs and JSON structure. Always retain a raw result pointer and pass through original content on failure.

Do not rewrite arbitrary user prompts or model outputs by default. Keep immutable prompt-cache prefixes unchanged. Token savings must be measured with the actual target tokenizer. Log original/compacted token counts and compactor latency. Validate downstream task quality and exact retrieval before enabling rules by default.

## 8. Context-aware speculative control

Record prompt tokens and current accumulated context for every speculative round. Benchmark acceptance separately for:
- prompt length buckets;
- early/middle/late decode positions;
- output lengths;
- general/coding/math/reasoning/tool/JSON domains;
- greedy and sampling regimes;
- cold/warm/reused prefix caches.

Do not assume context length monotonically reduces acceptance. Train and test any controller feature on held-out prompts and contexts.

A controller should maximize:
`expected committed tokens / (draft + verify + sync + cache-update wall time)`

Inputs can include draft acceptance by position, draft confidence, target entropy, context length, draft/verify time, block/tree size, GPU utilization, memory pressure and request category. Begin with a deterministic EWMA/cost-model controller; use learned policies only after a safe offline dataset exists.

## 9. VIVERE, OpenCodifier and model improvement

### VIVERE integration

Use VIVERE for:
- donor/target manifests and hashes;
- raw token-aligned hidden-state and logits extraction;
- selected intermediate layer capture;
- training/validation data construction and provenance;
- trace indexing and dataset QA;
- adapter artifact evaluation and registry metadata.

The current VIVERE donor adapter mainly exposes early/late final-token representations. Add a dedicated architecture-aware speculator capture interface that preserves every required token position and target quantization identity. Keep full-fidelity training tensors; rank-8 cards are lossy and are not a replacement for raw training features without an ablation.

### OpenCodifier/JEV integration

Inspect the existing classifier project and its real evaluation artifacts. Use it as an optional request-level classification prior (domain/category/complexity). Classifier output selects among compatible adapters/profiles but must have:
- calibrated confidence;
- general fallback on low confidence or unknown category;
- runtime acceptance feedback;
- no expensive classification per generated token;
- no adapter switch mid-generation unless cache invalidation/state compatibility is handled.

Keep integration optional and versioned. Do not create a compile-time dependency between repositories.

### LoRA training order

1. Verify the target/draft architecture and intermediate-state contract.
2. Build representative traces from the exact target model, revision, quantization and tokenizer.
3. Train one universal adapter / drafter baseline.
4. Measure held-out target agreement and real end-to-end throughput.
5. Add domain specialists only when they beat the general adapter.
6. Evaluate low/medium/high reasoning effort as labels and workload buckets; do not assume three adapters are needed.
7. Calibrate draft temperature per adapter and target sampling regime.
8. Register adapter metadata, target compatibility, hash, quantization, context range and benchmark receipt.

Never change target temperature as an unadvertised side effect of adapter routing. Target sampling semantics remain under request control; draft calibration is separate.

## 10. Phase plan and atomic tasks

### Phase 0 — Repository analysis and baseline (do immediately)

- [ ] Read root `README.md`, `AGENTS.md` (if present), `docs/README.md`, `docs/ROADMAP.md`, `docs/PRACTICES.md`, `01-qwen3-inference/GPU.md`, `scripts/server.py`, the server engine protocol, and current R20 implementation state.
- [ ] Inspect branch state, working tree, existing CLI flags, engine protocol, server session pool, KV layout, tokenizer and sampling path.
- [ ] Determine what is already implemented versus only documented. Do not duplicate API endpoints or existing features.
- [ ] Build and run current tests. Capture current no-change regression and hardware manifest.
- [ ] Establish an Inkling target-only llama.cpp reference on RTX 5060 Ti if compatible artifacts and memory allow; otherwise document the blocker precisely.
- [ ] Record target/draft file hashes, tokenizer, context, sampling, peak VRAM, TTFT, prefill tok/s and decode tok/s.
- [ ] Produce a code map and implementation-gap list; then start the first safe implementation task rather than ending with a proposal-only report.

**Gate:** reproducible build/tests and honest baseline or explicit blocker; no claimed new performance.

### Phase 1 — Telemetry and performance harness (R23)

- [ ] Add per-request IDs and per-generation-round timing events.
- [ ] Record draft time, verify time, sync/cache-update time, proposal count, accepted count by position and committed tokens.
- [ ] Record prompt tokens, current context length, output position, sampling, target/draft model hashes, quantization and adapter ID.
- [ ] Add deterministic trace export/replay without storing secrets or raw user data by default.
- [ ] Add scripts to summarize single-stream and aggregate results.

**Gate:** target-only and speculative runs produce comparable machine-readable metrics; replay reproduces decisions and outputs.

### Phase 2 — Turnkey server and scheduling configuration (R24)

- [ ] Audit existing `scripts/server.py`, `--engines`, engine selection, session ownership, prefix cache and API support.
- [ ] Define one-active-session FIFO default without forcing CPU thread count to one.
- [ ] Implement the smallest compatible `--max-concurrent-sessions` / config knob.
- [ ] Keep multi-session scheduling disabled unless explicitly configured.
- [ ] Standardize health, readiness, runtime status, request cancellation and queue telemetry.
- [ ] Provide one documented launch command and minimal config.
- [ ] Test OpenAI Chat Completions and Responses API clients.

**Gate:** default one-session launch works out of the box; additional requests queue safely; no change to target output.

### Phase 3 — Context efficiency layer (R25)

- [ ] Audit RTK command filters, pipeline model, RTK Proxy behavior and exact licenses.
- [ ] Decide whether to use an optional external RTK executable, native compatible filters, or both; do not vendor BUSL components without review.
- [ ] Implement deterministic filters for one high-value structured result family first (test output or Git status/diff).
- [ ] Preserve raw content retrieval, provenance, exact errors and source locations.
- [ ] Measure tokenizer-level savings and compactor CPU latency.
- [ ] Add safe fallback and semantic regression tests.
- [ ] Extend to compiler/linter output, logs and duplicate progress only after tests.

**Gate:** no arbitrary prompt rewriting; no regression in downstream task correctness; prefill/TTFT benefit is measured separately from decode tok/s.

### Phase 4 — Context-aware speculation control (R26)

- [ ] Build prompt/context/decode-position buckets for Inkling.
- [ ] Measure acceptance histogram, draft confidence, target entropy and time cost by bucket.
- [ ] Compare fixed draft lengths against a simple deterministic EWMA/cost model.
- [ ] Add calibrated draft-temperature experiments without changing target sampling.
- [ ] Add adapter/profile selection only at request boundaries initially.
- [ ] Add hysteresis and a general fallback to prevent noisy mode switching.

**Gate:** controller beats best fixed policy on held-out workloads in end-to-end single-stream tok/s without correctness changes.

### Phase 5 — Verification and longer candidate blocks (R27)

- [ ] Preserve a simple exact block verifier as the reference.
- [ ] Prototype tree candidate representation and bounded tree attention.
- [ ] Compare linear DFlash2 against candidate correlation / LiLiCorr-inspired selection.
- [ ] Test block lengths 4/7/8/12/16 and larger only when draft model supports training and memory.
- [ ] Prototype best-first tree verification and report candidate-node cost.
- [ ] Investigate two-level verification where low-precision screening cannot commit tokens.

**Gate:** exact target outputs, correct sampling, measured gain per total round time and VRAM.

### Phase 6 — Concurrent drafting and verification (R28)

- [ ] Study PaPaSpec prefix/depth-causal latent contract and prerequisites.
- [ ] Identify which target latents are available at each verification stage.
- [ ] Prototype overlap behind the existing DFlash2 implementation.
- [ ] Measure critical-path latency, drafter utilization, synchronization and acceptance gains.
- [ ] Preserve sequential fallback for unsupported target/drafter configurations.

**Gate:** repeatable single-stream gain; no speculative state race or target-output divergence.

### Phase 7 — Shared KV and cache strategy (R29)

- [ ] Separate shared cache allocator/manager from actual target/draft tensor sharing.
- [ ] Define cache ownership, format, sequence IDs, layer compatibility and lifetime.
- [ ] Benchmark separate draft KV, shared manager, target-KV reuse, selective cache and compression.
- [ ] Only reuse target KV when dimensions, positions, RoPE/layout and semantic requirements are compatible.
- [ ] Test cancellation, rollback, prefix reuse and session isolation.

**Gate:** correctness, lower memory/overhead and end-to-end benefit. Do not claim cache sharing merely because two models share an allocator.

### Phase 8 — Cooperative single-stream work graph (R35)

- [ ] Inspect existing CPU thread loops, GPU work submission, launch geometry, MoE dispatch and synchronization. Classify existing parallelism before adding more.
- [ ] Define a task graph for one target token step and one speculative verification round.
- [ ] Add serial reference execution and compare every intermediate/result against the cooperative path.
- [ ] Partition safe attention blocks, quantized matmul tiles, independent MoE expert branches, quant/dequant and independent staging work.
- [ ] Use deterministic barriers/reductions and a single authoritative state/commit owner.
- [ ] Test cache update, rollback, cancellation and error propagation across workers.

**Gate:** exact greedy token equality, sampling semantics preserved, no state races, and end-to-end gain over serial mode.

### Phase 9 — Cooperative worker auto-tuning (R36)

- [ ] Sweep internal worker counts 1/2/4/8/12/16/24/32/40/48 where hardware/runtime supports them.
- [ ] Measure committed tok/s, p50/p95 inter-token latency, CPU utilization, GPU occupancy/utilization, DRAM throughput, barriers, launches, VRAM/RAM, power and thermals.
- [ ] Fit a simple deterministic selection policy; do not begin with a black-box learned scheduler.
- [ ] Store hardware/model/kernel-specific profile with invalidation rules; retain explicit serial/manual overrides.

**Gate:** auto-selected worker profile is within measurement tolerance of the best tested profile on held-out prompts and does not regress correctness or tail latency.

### Phase 10 — VIVERE feature capture and universal adapter (R30)

- [ ] Inspect VIVERE current extractor APIs and audit real model-backed capture behavior.
- [ ] Define target feature schema with model/revision/quant/tokenizer/layer/position metadata.
- [ ] Capture token-aligned hidden states, logits and target-generated continuation traces.
- [ ] Store full-fidelity tensors or a documented lossless representation; use rank-r compressed artifacts only as an evaluated optional path.
- [ ] Build data splits by prompt/source/domain to prevent leakage.
- [ ] Train one universal target-specific adapter/drafter baseline.
- [ ] Evaluate acceptance by position/context and actual throughput.

**Gate:** reproducible extraction receipts, independent validation split, compatible adapter artifact and positive end-to-end result before deployment.

### Phase 11 — Domain and reasoning adapter router (R31)

- [ ] Create general/coding/math/tool/structured/reasoning labels.
- [ ] Evaluate OpenCodifier/JEV as a request-level prior against a simple heuristic baseline.
- [ ] Train specialist adapters only for domains with adequate trace volume and measurable headroom.
- [ ] Evaluate low/medium/high reasoning labels independently.
- [ ] Calibrate per-adapter draft temperature for each supported target sampling regime.
- [ ] Implement confidence threshold, general fallback and adapter manifest validation.
- [ ] Keep adapters fixed for a request unless safe cache invalidation is implemented.

**Gate:** router+adapter must beat general adapter on held-out end-to-end throughput without quality regressions. Classification accuracy alone is insufficient.

### Phase 12 — Heterogeneous work partition (R33)

- [ ] Profile GPU/CPU idle periods and transfer costs.
- [ ] Keep CPU request preprocessing, tokenizer, compaction and I/O off the GPU critical path.
- [ ] Evaluate async expert staging/offload only if the 16 GB memory plan requires it.
- [ ] Evaluate overlap of CPU and GPU tasks and independent CUDA streams.
- [ ] Avoid moving target compute to CPU unless A/B shows a net gain.

**Gate:** end-to-end single-stream improvement or necessary capacity improvement with quantified latency cost.


### Phase 13 — Packaged OMP coding harness (R37)

- [ ] Pin upstream oh-my-pi commit/version and MIT license; record setup/update procedure.
- [ ] Package a clean profile with Amortyx as an optional routing layer and llm.asm as an OpenAI-compatible local provider when available.
- [ ] Include curated tools, hooks, skills, commands and OpenCodifier integration with explicit permissions and trust boundaries.
- [ ] Define profiles for Pi-adapted UD-IQ3_XXS and Pi-spliced GSQ-RCO IQ3_S; verify exact model hashes, tokenizer, context/output limits, thinking effort, tool calling and DFlash2 compatibility.
- [ ] Test fresh-install agent workflows and measure task success, tool calls, input/output tokens, wall time and generated-token throughput.

**Gate:** fresh installation runs a real coding task end-to-end against a supported provider or local endpoint; all packaged skills/tools have ownership, tests and safety boundaries.

### Phase 14 — Multi-session serving (R32)

- [ ] Add explicit multi-session mode and admission control.
- [ ] Implement/benchmark continuous batching or sequence scheduling.
- [ ] Test 1/2/4/8/16 sessions where VRAM permits.
- [ ] Track aggregate and per-session throughput, queue time, latency, fairness and memory.
- [ ] Test with and without speculation; re-tune batch/verification policy at each concurrency.
- [ ] Preserve single-session default and performance regression gate.

**Gate:** multi-session mode improves aggregate throughput at stated concurrency without OOM; report per-session and p95 latency. It is not allowed to redefine the default single-stream objective.

### Phase 15 — Temper-driven optimization (R34)

- [ ] Add controlled parameter search for draft length, calibration, cache policy, controller thresholds and scheduler.
- [ ] Add kernel candidates only after profiling identifies a bottleneck.
- [ ] Ensure replay, correctness, memory, thermal and performance gates are read-only to proposers.
- [ ] Preserve near-misses and failed experiments.
- [ ] Promote only repeated end-to-end wins with review.

**Gate:** reproducible gain over the best fixed configuration; no hidden-test/correctness regressions.

## 11. Benchmark protocol

Use one GPU job at a time. Freeze model files, binaries, config and code commit for each run.

For one logical stream (independent session concurrency held at one), run separate sweeps:
- serial target-only baseline;
- cooperative target-only worker sweep at 1/2/4/8/12/16/24/32/40/48 where supported;
- fixed DFlash2 configurations and adaptive speculation;
- each candidate verification policy;
- token compaction off/on as a separate request-level dimension;
- prompt-length and accumulated-context buckets;
- several interleaved repetitions with median/p95 and thermal stability.

For independent multi-session runs (separate from cooperative worker count):
- same model, target/draft files, prompt sets and context;
- N=1/2/4/8/16 only when capacity allows;
- report aggregate and per-session rates, queue, TTFT, p95 inter-token latency and fairness;
- do not compare aggregate concurrency results to one logical stream without labeling them.

Minimum output schema:
`run_id, commit, model_hash, draft_hash, target_quant, draft_quant, tokenizer_hash, gpu, driver, context_start, context_end, prompt_tokens, output_tokens, session_concurrency, cooperative_workers, cpu_threads, gpu_streams, scheduler, speculation, draft_block, adapter, target_temp, draft_temp, top_p, draft_ms, verify_ms, sync_ms, accepted_by_position, committed_tokens, ttft_ms, cooperative_single_stream_tok_s, multi_session_aggregate_tok_s, per_session_tok_s, p50_itl_ms, p95_itl_ms, peak_vram_mb, host_ram_mb, correctness_result`.

## 12. Immediate agent execution instructions

The agent must not stop after writing or polishing documents.

1. Check current branch and working tree; preserve uncommitted user work.
2. Read the docs listed in Phase 0 and inspect the actual code paths.
3. Map all existing parallelism: request/session pool, CPU intra-op threads, GPU kernel blocks/warps, streams, Inkling MoE expert dispatch, memory transfers and speculative candidate width. Do not infer the meaning of a thread-count knob from its name.
4. Produce a concise implementation map: current API/server, engine protocol, model loader, KV manager, sampler, GPU execution, MoE/expert dispatch, tests and R20 state.
5. Run existing build/tests and capture the no-change baseline.
6. Reproduce the published Pi-adapted Inkling 5060 Ti llama.cpp reference where possible; run a wider held-out target-only set and pin all model/draft hashes.
7. Implement R23 telemetry/replay if no equivalent telemetry already exists. Capture cooperative workers and independent session count as separate fields.
8. Implement R24 one-logical-request API/server admission and queue configuration without forcing one worker.
9. Once the Inkling target executor and telemetry are valid, implement R35/R36 cooperative work graph and worker-count tuning. This is the primary throughput workstream; multi-session serving is later and optional.
10. Continue through context efficiency, adaptive speculation, advanced verification and VIVERE-backed training in dependency order.
11. Package R37 OMP only after the API, both model profiles and real coding-task benchmark are validated.
12. Keep each change atomic, tested, documented and measured; update roadmap/progress logs.
13. Commit/push only to the authorized planning branch and follow the repository's existing author/commit conventions.

## 13. Definition of done

- Turnkey local server and working OpenAI API.
- Default one-logical-session mode with cooperating CPU/GPU workers and hardware/model-specific auto tuning.
- Optional, measured multi-session mode.
- Transparent telemetry for TTFT, decode, committed tokens, accepted positions, cache and queue costs.
- Context-aware speculation and verification selected from measured evidence.
- Safe token/context compaction with raw fallback and semantic regression tests.
- VIVERE-backed reproducible training datasets and adapter manifests.
- Domain/effort routing with general fallback and no unsafe mid-request state switch.
- Performance claims separated into per-session and aggregate throughput.
- No unsupported promise of 2,000+ tok/s or linear scaling; results must be measured on declared hardware and workload.

## 16. Cross-project product sequencing and integration contract

The recommended portfolio sequence is **Amortyx commercial pilot first; llm.asm inference research continues as a bounded technical track; the OMP bundle joins once the model/runtime profiles are reproducible**. Do not make Amortyx onboarding wait for speculative-decoding research, and do not make llm.asm a release dependency for Amortyx's current cloud/provider routing.

### Product responsibilities

- **Amortyx:** local-first router, provider compatibility, token/context optimization, policy, measured savings, usage ledger, account/tier and commercial distribution.
- **llm.asm:** optional local inference backend with an OpenAI-compatible API; cooperative one-stream execution, KV/speculation/verification and hardware optimization.
- **oh-my-pi (OMP):** agent UX and workflow layer: sessions, tools, skills, hooks, commands and extensions. The upstream project documents native provider configuration and custom OpenAI-compatible providers; pin an exact release/commit and license before packaging.
- **OpenCodifier:** request/task classification prior and deterministic tool/agent decisions; retain abstention and general fallback.
- **VIVERE:** target-feature capture, dataset provenance, training data QA and speculator/adaptor research.
- **Temper:** safe, measured search over execution policies and kernels, behind correctness and end-to-end performance gates.

### Integration shape

```text
OMP coding agent
   |
   +-- task tools / skills / hooks / policy
   |
Amortyx (optional router / optimizer / accounting)
   |
   +-- selected cloud/provider route
   |
   +-- llm.asm local OpenAI-compatible endpoint
          |
       target model
       cooperative worker graph
       speculative drafter / verifier
```

The integrations are optional and independently usable:
- OMP can use Amortyx as a provider endpoint and llm.asm as a local provider where the relevant wire/API support has been validated.
- Amortyx should not assume llm.asm exists. If the local model is unavailable or ineligible, use the configured safe provider/fallback policy.
- llm.asm should not link against Amortyx, VIVERE or OMP. Use HTTP APIs, declarative profiles and versioned artifacts.
- OMP skills/tools/hooks must have explicit permissions, provenance and trust boundaries. Never enable arbitrary shell/network actions simply because they are bundled.

### Launch sequencing

1. Finish the bounded Amortyx launch-readiness scope and verify actual provider-reported savings across supported APIs. The Amortyx repository's current commercial-launch package is the status authority; its 2026-11/12 audit package identifies a staged free-pilot path and unresolved verification/owner gates. Re-read the live status before onboarding; do not treat an old audit or an implemented-but-unreleased branch as production proof.
2. A private free pilot can validate activation-free local routing and the savings/UX proposition once security, install, provider, privacy and accounting gates are satisfied. Paid GA remains separately gated by seller onboarding, entitlement-plan mapping and billing round-trip proof.
3. Keep the llm.asm branch focused on one reproducible Inkling target path, cooperative worker execution and speculative performance. Do not expand into a complete agent platform before the backend is useful.
4. Integrate the OMP bundle as a separately versioned, optional install/profile. Establish the model and task-quality matrix before calling it the default.
5. Publish combined end-to-end task results only after comparing the same task with the same acceptance criteria and accounting for local generation time, provider input/output/cache tokens, tool calls, retries, compaction time and task quality.

### Product-level evaluation

The useful metric is not just tokens/sec or the percentage removed from a prompt. For a validated task, compare:
- wall-clock time to successful completion;
- task correctness/pass rate and reviewer score;
- provider-billed input/output/cache tokens and dollar cost;
- local generated tokens, target decode throughput and draft acceptance;
- tool calls, retries and context/prompt tokens;
- setup time, failure rate and recovery behavior.

Do not multiply Amortyx token reduction, OMP output-token reduction, speculative speedup and cooperative worker scaling into one projected multiplier. Their effects overlap and interact. Measure the complete stack against a direct baseline and report each component's marginal contribution.

### OMP reference contract

The upstream [can1357/oh-my-pi](https://github.com/can1357/oh-my-pi) repository describes extensible tools, slash commands, skills, hooks and extensions, with native project/user configuration; its repository advertises MIT licensing. The [provider configuration guide](https://github.com/can1357/oh-my-pi/blob/main/docs/providers.md) documents custom OpenAI-compatible endpoints. The package should pin the exact tested revision and preserve upstream attribution/license files.
