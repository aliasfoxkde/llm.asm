# Research: Parallel Chat Architecture, single-stream inference, serving modes, and token efficiency

**Research snapshot:** 2026-12-03  
**Target:** `aliasfoxkde/llm.asm`, RTX 5060 Ti 16 GB / sm_120 / Fedora 44  
**Status:** Research and design proposal. No new runtime capability is claimed by this document.

## Executive direction

Build an out-of-the-box local inference server whose default configuration optimizes **one logical generation session using cooperative parallel execution**. This is not N independent users sharing a GPU. It is one request, one canonical target-model/KV lineage, one ordered committed token stream, and a scheduler that divides eligible work across cooperating CPU/GPU workers. Multi-user / multiple-session serving is a distinct optional mode.

The engine should hide backend complexity behind a small set of stable controls and an OpenAI-compatible API. Internally it should optimize target execution, MoE expert execution, tensor/operator parallelism, speculative branches, verification, cache management, request preparation, and safe context compaction. The primary research question is how much work can be parallelized within one target step or speculative round without violating autoregressive dependencies. Workers do not independently generate prose and concatenate it.

The research program has five connected loops:

1. **llm.asm** executes the target and measures real draft/verify behavior.
2. **VIVERE** captures target-aligned representations and provenance-bearing training data.
3. **OpenCodifier / JEV-like classification** can provide a workload/domain prior, subject to fresh calibration and runtime correction.
4. **LoRA/speculator training** learns target-specific draft behavior from captured traces.
5. **Temper** searches runtime and kernel configurations behind correctness and end-to-end performance gates.

Each project should remain independently testable and communicate through versioned artifact/API contracts rather than hard build-time dependencies.

## 1. Correct performance model: parallelize one logical stream

The owner's 50 tok/s × 16 workers × 50% efficiency = 400 tok/s hypothesis refers to **one logical generation stream**, not 16 independent user sessions. The arithmetic is valid under those assumptions, but the assumptions are unproven. It is achievable only if cooperative workers expose enough previously serialized, dependency-safe work and the GPU/CPU/memory subsystem has headroom.

Parallelism inside one request has distinct layers:

1. **Operator/tensor parallelism:** partition matrix tiles, attention heads/blocks, quant/dequant, normalization and output projection work across GPU blocks/warps and, when measured, CPU workers.
2. **MoE expert parallelism:** after routing selects active experts, schedule independent expert branches concurrently, then perform a deterministic weighted reduction. Inkling's top-8 experts are a high-value target; grouped GEMM may outperform eight independent launches.
3. **Safe pipeline overlap:** overlap weight/expert prefetch, host preparation, copies and independent kernels only when the dependency graph allows it.
4. **Speculative branch parallelism:** draft multiple candidate continuations and verify them together; commit only the exact target-accepted prefix.
5. **Draft/verify overlap:** overlap only when the drafter's causal inputs are already available (e.g. PaPaSpec-style designs).

All workers contribute to one dependency graph, one authoritative target KV/cache lineage, and one ordered commit stream. A worker must never independently sample a continuation and concatenate its text with another worker. Sequential autoregressive layer/token dependencies remain sequential unless speculation provides independently verifiable candidate paths.

Why 16 workers do not automatically provide 16×:
- They share compute units, memory bandwidth, cache, power, thermals and CPU/GPU links.
- If target kernels already saturate the bottleneck, extra threads add barriers, launches and contention.
- If the baseline underutilizes the GPU because of small kernels, serialized expert dispatch, excessive launch overhead or poor occupancy, decomposition may produce a real gain.
- CPU threads help with host orchestration, tokenizer, preprocessing, staging and CPU kernels; they do not multiply GPU capacity.
- Accepted speculative tokens are not a speedup multiplier; total drafting, verification, synchronization and cache costs define the gain.
- Context reduction primarily affects prefill, TTFT, KV footprint and long-context attention, not decode tok/s for an unchanged active context.

Measure a serial reference and cooperative worker sweep on one request, then measure any multi-session configuration separately.

### RTX 5060 Ti 16 GB: published Pi-adapted Inkling reference

The [Pi-adapted Inkling-2-Mini GGUF model card](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GGUF) reports a directly relevant llama.cpp run on an RTX 5060 Ti 16 GB (sm_120a), with the Pi-adapted `UD-IQ3_XXS` target, Q8_0 KV, temperature 0, seed 42, high reasoning effort, and five held-out Terminal-Bench 2.1 prompts:

| Mode | Decode tok/s | Relative to target-only | Reported acceptance |
|---|---:|---:|---:|
| Target only | 58.4 | 1.00× | — |
| DSpark Q8_0, n-max 3 | 84.9 | 1.45× | 56.8% |
| DFlash2 Q8_0, n-max 7 | 87.9 | 1.51× | 40.7% (~2.85 accepted tokens/round) |

The card also reports a best per-task result of 121.3 tok/s; this is a best case, not the five-prompt mean. These are publisher-reported llama.cpp measurements, not llm.asm results, and the small prompt set is not a broad performance distribution. Reproduce the exact workload locally before using it as a baseline. Source: [Pi-adapted Inkling GGUF model card](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GGUF), benchmark section, checked 2026-12-03.

The Pi training results on the card (Terminal-Bench 2.1 avg@3 44.2% → 56.9%, pass@3 56.2% → 70.8%, and on solved-by-both tasks about 38–40% fewer output tokens and 33% fewer tool calls) were measured using the upstream unquantized BF16+LoRA/vLLM path. They are promising harness/model evidence, not validated results for quantized GGUF or llm.asm.

The page also links a Pi-spliced GSQ-RCO quant. Its `IQ3_S` Pi-spliced variant is listed at approximately 11.57 GB with 0.0277 TB2.1 KLD / 92.9% same top-1 against the Pi-adapted Q8 reference; the non-Pi GSQ-RCO control is approximately 11.43 GB with 0.0287 KLD / 92.9%. These figures use their stated reference and should not be compared as though they shared the same baseline as the Pi `UD-IQ3_XXS` result. Run a same-workload head-to-head.

### Direct Inkling-2-Mini / DFlash2 evidence

The public [Inkling-2-Mini DFlash2 model card](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) reports a benchmark on one NVIDIA H200 using SGLang, an eight-position speculation configuration (seven drafted tokens in the benchmark), and official Inkling sampling defaults.

Its reported acceptance-length metric is completion output tokens divided by verification steps. It is **not** a claim that every draft block accepts six or seven tokens.

| Workload | Target-only tok/s | DFlash2 tok/s | DFlash2 speedup | DFlash2 acceptance length |
|---|---:|---:|---:|---:|
| GSM8K | 180.1 | 482.1 | 2.68× | 4.96 |
| MATH-500 | 190.5 | 525.8 | 2.76× | 4.97 |
| HumanEval | 190.2 | 475.9 | 2.50× | 4.80 |
| MBPP | 181.7 | 503.4 | 2.77× | 4.88 |
| MT-Bench | 190.7 | 387.3 | 2.03× | 3.90 |

These are publisher/model-card results on an H200, not predictions for the RTX 5060 Ti. They show why accepted tokens per verification step cannot be treated as a 4–5× throughput multiplier.

The same report separates concurrency results:

| Concurrency | Target-only aggregate tok/s (range across tasks) | DFlash2 aggregate tok/s (range) | DFlash2 speedup range |
|---:|---:|---:|---:|
| 1 | 180–191 | 387–526 | 2.03–2.77× |
| 8 | 845–919 | 1,158–1,524 | 1.37–1.80× |
| 32 | 1,462–1,577 | 2,206–2,909 | 1.48–1.92× |

Those figures demonstrate aggregate throughput scaling under that H200 serving stack, but also show that speculative speedup changes with concurrency. They do not imply linear scaling, and they say nothing directly about the 5060 Ti's fit, throughput, or latency.

A separate implementation report for Inkling-2-Mini on an AGX Orin 32 GB reports 25.99 tok/s target-only and 44.35 tok/s after optimizing DFlash2 K=4 draft kernels on its 36-prompt hybrid benchmark. This is useful independent evidence that drafter-kernel overhead matters, but it is not comparable to H200 numbers or the target workstation.

### Correct way to model the goal

For a single stream, optimize:

`R_1 = E[committed target tokens] / total wall-clock time`

Include draft generation, target verification, cache update/rollback, synchronization, sampling, and any CPU/GPU transfer.

For N concurrent streams, separately report:

`R_N = sum(output tokens across streams) / wall-clock time`

Also report per-stream throughput, time-to-first-token, queue time, tail latency, fairness, and memory. Do not present aggregate tok/s as per-user tok/s.

For cooperative execution, 50 tok/s × 16 workers × 50% parallel efficiency = 400 tok/s is arithmetic under an assumption, not a forecast. Workers must expose enough parallelizable work without saturating a shared resource. The published Pi-adapted 5060 Ti reference is 58.4 tok/s target-only and 87.9 tok/s DFlash2 on five prompts, a 1.51× result on llama.cpp—not 50 tok/s measured by llm.asm. Further speculation gains must be measured on top of cooperative execution rather than multiplied from independent optimistic estimates. The 2,000+ tok/s single-stream target is aspirational and unsubstantiated until measured with a declared model, context, workload and runtime.

The existing llm.asm ~345 tok/s result is for Ternary-Bonsai-1.7B on an 8 GB RTX 5060 Laptop GPU under WSL2. It is not an Inkling-2-Mini baseline. Establish a new 16 GB RTX 5060 Ti target-only baseline before forecasting.

## 2. Cooperative execution modes and turnkey server contract

### Terminology

- **One logical session (default):** one request and one ordered canonical token stream. Its work may execute across many cooperating CPU/GPU workers.
- **Cooperative workers:** worker threads/queues that execute dependency-safe tasks for the same request. They share the target session's authoritative state; they are not separate inference sessions.
- **CPU threads:** host/intra-op parallelism, tuned separately from cooperative task width.
- **GPU parallelism:** kernel blocks/warps and eligible streams remain active in serial-reference and cooperative modes.
- **Multi-session mode:** multiple independent logical requests with separate state and an explicit concurrency limit. This is optional and not the meaning of Parallel Chat.
- **Work partitioning:** use dependency graphs, barriers and deterministic reductions. Never concatenate independently generated text continuations.

### Proposed CLI contract

Keep the common path small and automatic:

```bash
llm-serve --model models/inkling-target.gguf
# starts a local API, defaults to one active session, auto backend plan
```

Advanced controls (exact names are proposals and must be reconciled with existing CLI conventions):

```text
--execution-mode cooperative|serial  # one logical stream; cooperative by default
--workers auto|N                       # cooperating tasks/workers within one request
--cpu-threads auto|N                   # host/intra-op CPU thread pool
--gpu-streams auto|N                   # only where backend scheduling benefits
--max-concurrent-sessions 1            # independent requests; default one
--scheduler fifo|continuous            # only relevant when sessions > 1
--device-plan auto|gpu|hybrid     # only enable hybrid when measured
--speculation auto|off|dflash2    # choose a supported speculator
--context-policy safe|off         # conservative tool/context reduction
--config path/to/llm.toml         # reproducible deployment profile
```

Do not ship knobs that are not implemented. Defaults should make the correct choice without requiring users to understand DFlash, KV caches, LoRAs, temperature calibration, or kernel selection. Advanced overrides are for controlled experiments.

### API contract

Preserve the existing OpenAI-compatible endpoints where implemented:

- `POST /v1/chat/completions`
- `POST /v1/responses`
- `GET /v1/models`
- `GET /health`

Add or standardize:
- `GET /metrics` (Prometheus-compatible, optional/configurable bind).
- `GET /v1/runtime` (active model, execution mode, session limit, scheduler, speculative mode, cache and context-policy status; no secrets).
- Clear readiness vs liveness reporting.
- Request/session IDs and cancellation that releases per-session state.
- Queue-time and active-session reporting.

The current `scripts/server.py` already documents chat-completions and Responses API support. The project objective is to make the supported API a turnkey, reliable entry point, not to duplicate endpoints or claim features that do not exist.

Out-of-box acceptance: one documented install/build path, one launch command, local health check, one OpenAI-compatible request, and deterministic defaults on supported hardware. Keep local binding secure by default; remote binding requires explicit configuration and authentication.

## 3. Context efficiency and RTK-inspired token reduction

[rtk-ai/rtk](https://github.com/rtk-ai/rtk) is a relevant reference, but its core use is not "make the model generate faster." Its Rust CLI compresses common developer-command output before it enters an agent context (the project reports up to 60–90% reductions for supported command output); its pipeline system extends this to selected reads and provider API traffic through an optional proxy. The current repository describes 100+ command filters, fallback to raw output if a filter fails, and an optional separate `rtk-proxy` daemon.

Licensing must be checked before integration: the RTK repository describes multiple editions. The OSS CLI edition is Apache-2.0; the full pipeline engine and RTK Proxy have BUSL-1.1 licensing, with different terms and binaries. Do not vendor or statically link components until the exact artifact, version and license are reviewed. Treat RTK as an optional external adapter/reference first.

### Proposed native context-efficiency layer

Build an independently testable, deterministic middleware for content that is safe to compact:

- Command output: collapse successful test output, preserve failures and assertions.
- Git status/log/diff: concise structured summaries with counts and paths; retain a raw retrieval path.
- Build/lint/test output: group repeated warnings and preserve unique errors, file paths and line references.
- Tool results: remove ANSI redraws, duplicate progress lines, irrelevant boilerplate, and repeated unchanged sections.
- Large file reads/search results: return focused ranges with exact file/line provenance; never silently discard a requested range.
- Repeated conversation/tool context: reuse cached immutable prefixes and avoid resending identical content where the API protocol allows it.

Rules:
1. Never rewrite arbitrary user prompts by default.
2. Preserve code, commands, stack traces, error text, identifiers, file paths, JSON structure and source line references unless a specific verified rule says otherwise.
3. Every compactor must be deterministic, bounded, auditable and reversible through a raw-result reference.
4. On parser/filter failure, pass through original content.
5. Keep prompt-cache-stable prefixes byte-identical; apply transformations to eligible dynamic tool results or suffixes.
6. Record original bytes/tokens, compacted bytes/tokens, rule ID/version, fallback and latency.
7. Use the actual model tokenizer for token savings; byte savings are not token savings.
8. Offer `off`, `safe`, and experimental policies. Safe mode only applies proven structural filters.
9. Do not summarize by another LLM on the critical path unless measurements show its cost is lower than the saved prefill/decode cost and the user has enabled it.

### What token reduction changes

Reducing input/tool-result tokens can improve request wall-clock time, time-to-first-token, prefill throughput, KV-cache footprint, and the number of requests that fit in memory. It can also reduce repeated-context traffic and costs in agent workflows.

It does **not** automatically increase steady-state decode tok/s for a fixed target model and unchanged active context. As generation proceeds, the input context grows with output tokens, so context-length effects must be measured throughout the decode trajectory.

Measure semantic fidelity as well as token reduction: answer quality, tool correctness, retrieval recall, exact error reproduction, and whether a compacted result still supports the next action.

## 4. Context length is a first-class speculative variable

Draft acceptance can change with:
- Prompt length and composition.
- Current absolute context length during decoding (prompt plus generated tokens).
- Position and distribution of generated reasoning tokens.
- Repeated versus novel context.
- Tool outputs and structured content.
- Target quantization and target/draft feature mismatch.
- Sampling parameters and token entropy.
- Domain and request type.

Do not assume acceptance always falls as context grows, nor that a smaller prompt always increases acceptance. Context changes attention patterns and the target distribution; the effect is model- and workload-dependent.

Required benchmark buckets (adapt to the model's supported context):
- Prompt length: 128–512, 513–2K, 2K–4K, 4K–8K, 8K–16K, and longer only where supported.
- Decode position: early, middle and late generation windows; record actual accumulated context.
- Output length: short, medium and long.
- Workload: general chat, code, mathematics, reasoning (effort-labelled), tool calls, structured JSON.
- Sampling: greedy and representative temperature/top-p regimes.
- Prefix state: cold, warm/reused, and after tool round trips.

Log acceptance by draft position and context bucket, not just one aggregate acceptance ratio. The adaptive controller may use context length as a feature only after held-out evaluation demonstrates predictive value.

## 5. Speculative-decoding architecture and current evidence

### DFlash2 and Inkling reference

The current roadmap task R20 remains the first Inkling speculative implementation target. Use the paired Inkling DFlash2 draft and the target's exact feature/quantization contract. Treat native DSpark and DFlash2 as distinct methods.

The Inco AI Inkling DFlash2 model card reports 7 drafted positions and acceptance lengths of 3.90–4.97 across its five workloads. At concurrency one its DFlash2 speedups range from 2.03× to 2.77× on an H200. The result is an appropriate reference point, not a guarantee for llm.asm.

An independent [PolyStrata Inkling DFlash2 issue](https://github.com/simplexai-labs/PolyStrata/issues/339) reports an AGX Orin 32 GB implementation on a 36-prompt hybrid benchmark: plain decode 25.99 tok/s, DFlash2 K=3 39.57, and a later optimized K=4 path 44.35 tok/s. It also notes that a DFlash2 call initially cost about 15 ms, roughly 2 ms more than DSpark. This is evidence that draft-kernel efficiency is material, but it is a different device and software stack.

### Parallel-parallel drafting

[PaPaSpec, arXiv:2611.37439 (November 27, 2026)](https://arxiv.org/abs/2611.37439) runs a multi-layer latent-conditioned parallel drafter concurrently with target verification. Its prefix/depth-causal conditioning is designed so drafter layers only consume target latents already computed. The authors report 3.44–5.98× autoregressive speedups across seven H100 single-request benchmarks, 19–31% over DFlash and 9–18% over D-PACE. Its vLLM results report additional gains in single-batch and multi-batch serving.

This is a high-priority research direction for the single-session objective because it aims to hide drafter latency behind verification. It is not a drop-in configuration for existing DFlash2 weights.

### Related work and novelty boundary: PaPaSpec and SpecStream

PaPaSpec is a direct prior-art baseline for overlapping latent-conditioned drafting with target verification. Its November 27, 2026 paper uses prefix/depth-causal conditioning so the drafter consumes only target latents already computed; the authors report single-request H100 gains across math, coding and chat. This means draft/verify overlap itself is not a novel claim here.

[SpecStream](https://arxiv.org/abs/2609.33184) (September 27, 2026) is also relevant to low-memory systems: it overlaps drafting with streamed KV restoration, keeps candidate rollback local and uses target-priority scheduling to limit interference. Its reported results concern long-context KV offload and Qwen3/InternLM2.5 workloads. Include it where the target/runtime supports a fair reproduction.

The candidate systems gap is narrower: a phase-aware, contention-aware scheduler for one local logical stream that separately allocates host threads, cooperative work width, GPU streams, expert execution and safe transfers, and that jointly responds to the selected reasoning/speculation profile. This must be compared to PaPaSpec/SpecStream where compatible; do not describe already-published overlap as a new algorithm.

### Core architecture principles

- Drafter output is provisional; target verification remains authoritative.
- Greedy output must match target-only output exactly.
- Sampling must preserve the target probability distribution, including residual correction.
- Draft time + verifier time + synchronization + cache work determine speedup.
- Dynamic draft length should optimize expected committed tokens per wall-clock time, not acceptance percentage alone.
- Tree width, depth and verifier batch size need bounded search to avoid excessive target compute and memory.
- Low-precision screening may only prune candidates; it cannot commit tokens or replace exact target verification.
- Extended draft lengths (12/16/24/32) are training and kernel research targets, not assumed supported or beneficial settings.

## 6. Multi-project feedback loop

### llm.asm
Owns inference execution, target feature exposure, speculative verification, request scheduling, cache lifecycle, API, telemetry and benchmarks.

### VIVERE
Owns extraction manifests, token-aligned representation datasets, provenance, dataset QA, compression studies and export formats. For draft training, preserve raw or losslessly stored token-aligned hidden states/logits. Rank-8 VIVERE cards may be valuable for indexing/retrieval but are lossy (the current Qwen3.5-4B audit reports ~30% explained variance at rank 8 on its synthetic corpus); do not use them as a substitute for full-fidelity training features without a measured ablation.

VIVERE's existing donor adapter mainly captures configured early/late final-token states. A DFlash/speculator capture interface needs arbitrary architecture-aware layers, per-position states, exact token alignment, logits, target quantization identity, and reproducible hooks.

### OpenCodifier / JEV-like classifier
Use the user's successful classifier work as a candidate routing prior: general, coding, math, tool-use, reasoning, structured output, etc. The router's classification must be calibrated and must not be the sole authority. Use confidence thresholds, a general fallback adapter, and online acceptance feedback. Avoid expensive classification on every token; classify once per request or at a safe boundary.

### LoRA/speculator training
Begin with one universal target-specific adapter/drafter. Add domain adapters only where held-out acceptance and end-to-end speed improve. Reasoning effort labels (low/medium/high) are training/evaluation dimensions, not assumed separate adapters. Do not dynamically switch adapters mid-sequence unless cache/state invalidation or adapter-independent state is proven correct.

### Temper
Optimize only after telemetry and deterministic replay exist. Search draft length, calibration, kernel shape, buffer reuse, scheduling and verifier policies using paired correctness/performance gates. Preserve negative results.

## 7. Required benchmark matrix and acceptance gates

Every benchmark must identify model revision/hash, target and draft quantization, tokenizer, hardware, driver, kernel commit, context, prompt/output tokens, sampling, session count, scheduler and cache state.

| Dimension | Required measurements |
|---|---|
| Single session | target-only and speculative tok/s, TTFT, inter-token latency, p50/p95, peak VRAM |
| Speculator | draft time, verifier time, synchronization/rollback time, proposals, acceptance by position, committed tokens/round |
| Context | prompt length, accumulated context at each measured window, output length, acceptance by context bucket |
| Multi-session | aggregate tok/s, per-session tok/s, queue time, TTFT, tail latency, fairness, memory |
| Token efficiency | input tokens/bytes before/after, compactor latency, semantic fidelity and raw fallback |
| Training | dataset manifest, target hash/quant, adapter config, seed, train/validation split, held-out acceptance and end-to-end results |

Correctness and performance gates:
- Target-only reference remains available.
- Greedy speculative outputs are identical.
- Sampling distribution is validated statistically and against exact reference implementation.
- Cache/session state never crosses requests.
- Compaction preserves critical command/error/code information and raw output remains retrievable.
- No performance claim from draft acceptance alone.
- Claim a throughput win only when repeated end-to-end A/B runs exceed measurement noise.
- Single-session and multi-session wins are reported separately.

## 10. Sources and review notes

- RTK repository and current README: https://github.com/rtk-ai/rtk (reviewed 2026-12-03).
- oh-my-pi upstream and provider configuration: https://github.com/can1357/oh-my-pi and https://github.com/can1357/oh-my-pi/blob/main/docs/providers.md.
- RTK Proxy README and license: https://github.com/rtk-ai/rtk/tree/develop/proxy (BUSL-1.1; separate binary).
- RTK Engine README and license: https://github.com/rtk-ai/rtk/tree/develop/engine (BUSL-1.1; separate pipeline engine).
- PaPaSpec: https://arxiv.org/abs/2611.37439 (2026-11-27).
- Inkling DFlash2 model card and benchmarks: https://huggingface.co/incoai/Inkling-2-Mini-DFlash2.
- PolyStrata Inkling DFlash2 implementation report: https://github.com/simplexai-labs/PolyStrata/issues/339.
- Existing llm.asm Inkling / DFlash2 plan: [2026-12-02 plan](../planning/2026-12-02-inkling-dflash2-rtx5060ti.md).
- VIVERE source and extraction audit: https://github.com/aliasfoxkde/VIVERE.
