# MoEShift audit: SSD-backed MoE expert working sets

**Audit date:** 2026-12-09  
**Repository:** [davide-troiani/moeshift](https://github.com/davide-troiani/moeshift)  
**Audited revision:** main at 0c54edd935f9166ac3a79ed099b132fbec0a4454  
**Scope:** README, architecture and LES documentation, configuration and benchmark tooling, expert extraction, SSD readers, slot/cache scheduling, Metal resident/missing graph path, server lifecycle and focused tests.

This is a source/documentation audit. The project was not built or benchmarked on Apple Silicon during this review. Reported performance figures below are project-published measurements, not independent reproductions.

## Executive assessment

MoEShift is a technically substantive, narrowly scoped system for running selected Mixture-of-Experts models on Apple Silicon when the full model does not fit comfortably in working memory. Its defining contribution is not simply moving expert tensors to disk. It constructs an explicit storage hierarchy and schedules expert residency around model execution:

1. Extract and repack routed expert tensors into layer-local, expert-major files while preserving their original quantized bytes.
2. Keep large expert banks available for prefill, when many experts may be active across a batch.
3. Switch to small per-layer decode windows, retaining recently and frequently used experts.
4. Predict likely experts in the next MoE layer and start bounded reads while the current layer computes.
5. Run resident experts while missing experts are still being read, then wait only at the missing-expert dependency.
6. Reclaim the unused prefill memory ranges during decode and restore them when the next prefill begins.

**Recommendation for llm.asm:** adopt the architecture as a research direction, not as a code port. The model-specific graph work and Metal memory management are not portable. The general ideas—expert packing, explicit storage tiers, phase-specific budgets, demand-aware retention, predictive reads, asynchronous transfer/computation overlap, and exactness gates—are transferable. However, SSD offload should remain an optional capacity tier, not a default performance mode. First prove that the target MoE model, quantization and hardware have an acceptable memory/I/O/energy tradeoff.

The strongest caveats are equally important: MoEShift's documented serving mode handles one inference request at a time; the optimized path is Apple Silicon + Metal specific; and its community benchmark is useful but too narrow to establish multi-agent, cold-storage, energy or concurrent-serving performance.

## What the implementation actually does

### 1. Offline expert extraction and storage format

The preparation tool is **tools/moe/experts.py**. It reads GGUF metadata and routed-expert tensors across model shards, checks that the expert axis and byte lengths agree with model metadata, then writes layer-local files and a JSON manifest.

The files use a layer-major, expert-major arrangement. For each layer and expert, the packed file places the available routed tensor families next to one another (gate, up, down, or fused gate/up). The manifest records tensor identity, shape, quantization type, block size, exact byte count, bytes per expert, source shard and offset, packed offset, and expert stride.

Important implementation choices:

- The packer copies tensor bytes; it does not requantize or dequantize them.
- File and manifest writes use a temporary file, flush/fsync, and atomic rename.
- The verification command checks metadata against the source GGUF and compares every extracted expert byte-for-byte.
- The loader can create expert tensors from the manifest when routed tensors have been stripped from the GGUF; it validates the tensor byte size before virtualizing it into expert slots.
- The runtime writes expert bytes into CPU-addressable Metal buffers rather than staging them through an unrelated private-GPU allocation.

This separation is highly reusable: the original checkpoint remains the source of model metadata and non-routed tensors, while the prepared expert store is an independently verifiable data plane.

Audit note: the manifest records source model paths. Treat it as a local preparation artifact and sanitize it before publishing. The packer’s file-level atomic writes do not by themselves make a multi-file extraction a single all-or-nothing directory transaction; interrupted preparation must be rerun and verified before use.

### 2. Separate prefill and decode memory budgets

MoEShift does not use one fixed expert cache for every phase.

| Profile | Prefill expert bank | Decode recent window | Protected slots |
|---|---:|---:|---:|
| Qwen4-35B-A3B | 256 | 12 | 6 |
| Qwen 3.8 Flash Next | 512 | 12 | 24 |
| Inkling 2 Mini | 128 | 12 | 6 |

The decode window also reserves a bounded lookahead area; the shipped profiles use prediction depth 3. Protected capacity is a second logical tier, not another copy of the expert weights. Recent/protected promotion and demotion update slot metadata rather than moving expert bytes.

Prefill uses a larger shared bank and bounded microbatches (the documented default maximum is 3,072 tokens). This improves reuse across prompt rows and can justify staging a whole layer when the active set is dense enough. Decode instead uses small per-layer windows because each token typically selects far fewer experts.

This phase split is a major design lesson for any future MoE engine: prompt ingestion and autoregressive decode have different routing density, reuse patterns, latency constraints and memory economics. A single capacity or replacement policy is unlikely to be optimal for both.

### 3. Demand reads, lookahead and cache ownership

The actual router's selected expert IDs remain authoritative. The scheduler uses them to decide what must be computed. A next-layer prediction is only an I/O hint and an eviction hint; a prediction cannot replace an actual expert selection or remove required computation.

The lookahead path uses the next layer's router with the current hidden representation. It can predict a bounded number of expert IDs, deduplicate them, and dispatch a worker to read them. The shipped profiles predict three experts and read two by default. A configuration can also predict without issuing reads, leaving predictions available only to protect likely-needed entries from eviction.

Two details are especially instructive:

- A slot claimed by a prefetch worker is marked pending. The main path cannot overwrite it or mistake partial bytes for a valid cache entry.
- The worker reads without holding the cache mutex. The main path accepts a completed prediction for the expected layer; otherwise it performs the normal demand read. It does not wait for an entire speculative read batch to finish.

The source documents earlier versions that waited for all lookahead reads and paid tens or hundreds of milliseconds per token. The current design explicitly avoids turning prefetch into a synchronization barrier. This is one of the most important lessons to carry forward: **prefetch is beneficial only when it is genuinely asynchronous and non-blocking; incomplete predictions must degrade into ordinary demand reads rather than stall the decode loop.**

The reader uses positional vector reads (preadv on the documented path) and a configurable worker count; the source default is four I/O threads. The implementation also records reads, bytes, misses, prefetch hits, skipped jobs and waits to expose whether lookahead is useful.

### 4. Demand-LRFU protected decode cache

The replacement policy in **src/llama-moe-protected-cache.h** maintains recent and protected groups. It scores each expert using actual demand:

    score[e] = 2^(-1/32) * score[e] + requested[e]

The half-life is fixed at 32 layer/loop visits. An actual router request contributes one vote whether it hits or misses. A prefetch alone contributes no vote. Protected hits can promote an expert to the recent group; eviction first prefers non-requested and non-predicted entries. Pending reads and current demand constrain victim selection.

This is a lightweight demand-LRFU policy, not a learned predictor. It should be compared against LRU, LFU, LRFU and trace-driven policies before copying its constants. The project itself says the 32-visit half-life is a heuristic, not a measured optimum for every workload.

### 5. Resident/missing execution overlap

For supported Metal graph shapes, the runtime divides selected expert work into three phases:

- ALL: ordinary expert execution.
- RESIDENT: experts whose bytes are already in the active cache.
- MISSING: experts whose reads are still pending or have just completed.

The graph submits resident work while SSD reads are in flight, waits for readiness at the missing-expert dependency, computes the missing portion, and combines the selected-expert outputs before applying router weights and reduction. Unsupported layouts fall back to the ordinary path.

This is the core latency-hiding mechanism. Prefetch alone cannot guarantee a win. The engine must have enough independent compute to cover the storage and transfer latency, and the synchronization must happen at the latest correct dependency—not before the useful resident work.

On a discrete NVIDIA GPU, the equivalent path is materially different: SSD to bounded pinned-host staging, then asynchronous host-to-device copies, with CUDA events or an equivalent backend synchronization primitive. A direct port of Metal shared-buffer assumptions would be incorrect.

### 6. Phase memory reclamation and auxiliary SSD rows

MoEShift synchronizes outstanding expert readers and GPU work before switching phases. It then invalidates affected mappings and changes active Metal buffer ranges so unused shared-prefill expert ranges can be released to macOS while virtual addresses remain reserved. Decode windows stay active. The next prefill restores the memory ranges before use.

This is a platform-specific implementation of a more general idea: reserve a stable logical address/layout while changing which physical pages or ranges are committed for each phase. The exact APIs and safety conditions are backend/OS-specific.

Qwen4's large PLE table has a separate SSD-row reader. It reads 16 KiB pages with a bounded 32 MiB LRU page cache. That is a useful pattern for auxiliary lookup/indexer tables that are too large to keep fully resident, but it should be benchmarked separately from routed expert paging.

### 7. Server and lifecycle boundaries

The public application is a localhost HTTP server with a separate model worker. It serializes inference behind one inference lease; **the documented application supports one active inference request at a time**. It is not a multi-request batch scheduler and does not demonstrate high-concurrency agent serving.

The worker has an explicit parent-lifetime guard so model resources, SSD readers and GPU keepalive do not survive an unexpectedly terminated server. The project also validates a small allowlist of runtime environment settings and does not inherit arbitrary tuning variables into the worker.

The keepalive feature runs a small Metal compute workload to avoid GPU clock drops during short I/O gaps. It is opt-in/configurable and the documentation says the behavior was tested only on M4 Pro. It increases idle GPU activity and power draw while the worker exists. Do not assume it is a universal optimization or enable it without measuring power, temperature and responsiveness.

The architecture documentation states that speculative decoding is not part of the supported execution settings. There is a narrow Qwen4 MTP path in the worker launcher, but that should not be treated as general speculative-decoding support.

## Published results and benchmark audit

The README reports Qwen4-35B-A3B UD-Q4_K_M on an M4 Pro Mac mini with 24 GB unified memory:

| Measurement | Short prompt (83 input tokens) | Long prompt (6,071 input tokens) |
|---|---:|---:|
| Total RAM occupied | 3.5 GB | 3.7 GB |
| Prompt processing | — | 339.63 tok/s |
| Generation | 20.00 tok/s | 19.08 tok/s |
| Wall time for a 512-token reply | 27.35 s | 47.65 s |

The README says each column is the median of three runs after one warmup, with prompt caching disabled. This is a useful demonstration of the capacity tradeoff, but it is an author-reported result on one Apple Silicon system, one model/quantization and two prompt sizes. It is not a cross-backend comparison.

The community runner is privacy-conscious and deterministic enough to reproduce its fixed requests: two saved prompts, temperature 0, seed 42, prompt cache disabled, one warmup and three measured repetitions. It stores an allowlisted JSON report with the prompt payload hashes, timing fields, usage, finish reason and per-run/median values; it does not upload automatically or include raw prompts/responses, configuration or machine identity.

The protocol is intentionally small. It does not measure concurrency, multiple agents, cold-storage performance, SSD IOPS/bandwidth, GPU power, tokens/joule or process memory. The docs explicitly note that the expert cache and macOS file cache remain warm; it is a warm-run protocol, not a cold-SSD benchmark. Its two fixed prompts and three measured repetitions are insufficient for a robust cache-policy or serving-scheduler claim. The README also notes that its historical 256-output-token comparison used a different procedure from the current community protocol.

**For our benchmark harness:** retain the privacy and provenance discipline, but add cold/warm tiers, varied output categories, real multi-turn agent traces, concurrency/arrival-rate tests, memory and I/O telemetry, hardware power/energy, and enough repeated samples for spread/confidence reporting. Preserve the raw per-run samples and separate measured process memory from system-wide swap.

## Strengths

1. **Byte-preserving data preparation.** The packer and verifier separate conversion/layout work from runtime execution and make exact source-byte checking practical.
2. **Phase-specific residency.** Large prefill banks and small decode windows model distinct workload phases instead of forcing one policy to serve both.
3. **Non-blocking lookahead.** Pending-slot ownership, lock-free I/O intervals and graceful demand fallback avoid a common prefetch synchronization failure.
4. **Demand-aware protection.** Recent and protected tiers make better use of recurrent expert locality than an undifferentiated LRU, while predictions are only hints.
5. **Correctness boundaries.** The actual model router remains authoritative, and unsupported execution layouts retain a fallback path.
6. **Focused tests.** The project has dedicated tests for protected-cache policy, active memory ranges, Metal phase semantics, SSD rows, KV growth/state compatibility, router behavior, onboarding and synthetic inference.
7. **Resource lifecycle.** The worker/process relationship and GPU keepalive shutdown behavior are explicitly handled.

## Limitations and risks

| Finding | Severity | Why it matters to llm.asm |
|---|---|---|
| Apple Silicon + Metal-specific fast path | High | No direct reuse for the current x86/NVIDIA execution path. Port the scheduling contract, not Metal code. |
| One active request | High | This does not solve high-concurrency serving or multi-agent throughput. |
| SSD decode energy and latency | High | Repeated expert reads can dominate per-token energy and expose latency even with prefetch. |
| Narrow verified architecture/quant matrix | Medium | Same architecture ID does not establish correctness for every checkpoint or quantization. |
| Small public benchmark | Medium | Not enough to establish cold-storage, concurrency, cache-policy or energy gains. |
| Fixed LRFU half-life and preset capacities | Medium | Useful baseline, but should be calibrated on captured route traces and workload classes. |
| Prefetch can skip when prior work is still busy | Medium | Predictor throughput is bounded by the speed of storage and the decode cadence. It must not be on the critical path. |
| GPU keepalive increases idle power | Medium | Can improve performance while reducing efficiency and background responsiveness. |
| Model preparation/manifest coupling | Medium | GGUF shards, manifest and expert files must remain a matching set; verify before use and do not publish unsanitized source paths. |

## Related research and how it changes the design

| Work | Relevance | Implication |
|---|---|---|
| [FlashMoE: SSD offloading for edge MoE inference (arXiv:2601.17063)](https://arxiv.org/abs/2601.17063) | Closest direct comparison: SSD-resident experts and a lightweight learned cache policy combining recency and frequency. | Compare MoEShift-style fixed LRFU against trace-trained cache replacement. Keep the predictor cheaper than the I/O it aims to save. |
| [SSD Offloading for LLM MoE Weights Considered Harmful in Energy Efficiency (arXiv:2508.06978)](https://arxiv.org/abs/2508.06978) | Quantifies the power cost of moving expert weights from HBM/DRAM to SSD; reports up to roughly 12× per-token energy versus an HBM baseline for analyzed cases. | Measure tokens/joule and I/O bytes/token. Prefetch may hide time, but it does not remove the energy cost of flash reads. |
| [Diff-MoE (SC 2025)](https://doi.org/10.1145/3712285.3759903) | Priority-tiered global-hot, local-hot and cold expert caches plus a predictor; specifically addresses batched inference and communication bottlenecks. | A multi-request design needs shared/global locality and per-request temporal locality, not just one per-layer cache copied from a single-stream implementation. |
| [DuoServe-MoE (arXiv:2509.07379)](https://arxiv.org/abs/2509.07379) | Explicitly separates prefill and decode scheduling; uses a two-stream CUDA prefill pipeline and layer-level lookahead prediction for decode. | Strong cross-backend precedent for phase-specific budgets and async transfer/compute overlap. |
| [PowerInfer (SOSP 2024)](https://arxiv.org/abs/2312.12456) | GPU/CPU hybrid execution that exploits activation locality and adaptive prediction. | The storage hierarchy need not be only GPU vs SSD; CPU/DRAM is an intermediate tier for hot/cold placement. It is not the same as routed-expert SSD paging. |
| [DynamicInfer (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0b9762d1f15c68057275fa18d384c1a8-Abstract-Conference.html) | Runtime-aware hierarchical neuron caching and activation-aware prefetch for consumer GPUs. | Supports profiling and dynamically adapting placement rather than relying exclusively on static hot/cold partitions. Its neuron setting is adjacent, not identical to MoE expert paging. |
| [FlashMoE: Fast Distributed MoE in a Single Kernel (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/918d938bd209e5b56072777366f8a211-Abstract-Conference.html) | A separate project with the same name, focused on GPU-resident inter-GPU communication and a persistent kernel—not SSD offload. | Do not conflate it with the SSD-offload FlashMoE paper. Its persistent-kernel and communication/compute fusion ideas are a later, multi-GPU optimization lane. |

## Fit for llm.asm

The present llm.asm inference path is a compact x86-64/NVIDIA-oriented engine and does not yet provide the general MoE model/route/quantization contract that this feature requires. SSD paging is therefore not an immediate kernel task. Before implementation, confirm that a target model can already execute correctly in a fully resident baseline or define the missing MoE architecture support as a separate prerequisite.

For a discrete NVIDIA target, the likely data path is:

1. SSD expert file → bounded asynchronous positional read → pinned host staging buffer.
2. Pinned host staging buffer → asynchronous CUDA copy into a GPU expert slot.
3. CUDA event/readiness record → resident expert computation overlaps the copy.
4. Missing expert computation starts only after its matching slot is ready.
5. Router output from the actual forward pass remains the sole authority for which experts contribute.

Keep three explicit tiers in the design: GPU-resident active experts, host-resident cache/staging, and SSD-backed cold experts. Avoid CUDA unified-memory oversubscription as an implicit cache policy; make byte movement, ownership and readiness explicit. Keep this feature optional and outside the small bare-metal/kernel image.

**Do not build the predictor first.** First capture real expert traces and establish storage throughput, transfer latency, active-set size and compute overlap. Start with LRU/LFU/LRFU baselines, then evaluate a lightweight learned policy from the FlashMoE/Diff-MoE literature if the trace data justifies it.

## Proposed acceptance gates

- Same model, tokenizer, quantization, prompts, context and sampling for resident and offloaded arms.
- Exact expert-byte/manifest verification and a clean failure on mismatched model files.
- Identical greedy token sequences where the arithmetic path is unchanged; otherwise logit/KL and perplexity gates against a fully resident reference.
- No incorrect expert IDs, missing slot writes, stale mappings or partial-read publication under cancellation, I/O failure and phase transitions.
- Report prefill and decode separately: prompt throughput, TTFT, decode tok/s at several context depths, bytes read/token, cache hit rate, prefetch usefulness, exposed I/O wait, peak VRAM/RAM and CPU overhead.
- Measure warm and cold storage conditions separately. Report SSD model, filesystem, power state and measured read throughput.
- Measure GPU board power and whole-system power where available; report tokens/joule as well as tokens/second.
- Test one stream first, then 2/4/8 concurrent streams only after cache ownership and scheduler semantics support it.
- Require a repeatable end-to-end improvement or a clearly justified capacity-only use case. Do not accept a cache-hit-rate improvement as proof of inference speedup.

## Source map

Pinned MoEShift files reviewed:

- [README.md](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/README.md) — product claim and published M4 Pro result.
- [docs/architecture.md](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/docs/architecture.md) — storage hierarchy, routing and phase execution.
- [docs/les/adaptive-prefill.md](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/docs/les/adaptive-prefill.md) — prefill/decode budgets and phase transitions.
- [docs/les/protected-decode-cache.md](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/docs/les/protected-decode-cache.md) — LRFU policy and per-model capacity.
- [tools/moe/experts.py](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/tools/moe/experts.py) — extraction and byte verification.
- [src/llama-moe-slot.cpp](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/src/llama-moe-slot.cpp) — asynchronous reads, prefetch, slot ownership and cache integration.
- [src/llama-moe-protected-cache.h](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/src/llama-moe-protected-cache.h) — demand-LRFU policy.
- [src/llama-moe-tensor-loader.cpp](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/src/llama-moe-tensor-loader.cpp) — expert tensor virtualization and phase-specific windows.
- [src/llama-ssd-rows.cpp](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/src/llama-ssd-rows.cpp) — bounded PLE page reader.
- [benchmarks/README.md](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/benchmarks/README.md) and [benchmarks/run.py](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/benchmarks/run.py) — benchmark protocol and privacy.
- [docs/build.md](https://github.com/davide-troiani/moeshift/blob/0c54edd935f9166ac3a79ed099b132fbec0a4454/docs/build.md) — focused test commands and real-model validation boundaries.

