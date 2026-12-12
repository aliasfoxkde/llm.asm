# Research paper review: LLM runtimes, KV memory and speculative decoding

**Review date:** 2026-12-08  
**Scope:** curated arXiv pass across serving runtimes, KV allocation/retention/quantization, long-context reasoning and speculative decoding. This is not an exhaustive systematic review. Author-reported results are workload-specific.

## Paper matrix

| Paper | Submitted | Contribution | Relevance | Priority |
|---|---:|---|---|---|
| [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180) | 2023-09-12 | Block-based KV allocation/sharing inspired by virtual memory | Block allocator and multi-session scale; attention indexing must translate blocks | Medium |
| [SGLang](https://arxiv.org/abs/2312.07104) | 2023-12-12 | Structured LM programs, RadixAttention, compressed FSMs | Separate control flow from execution; radix cache only if branching/sharing justifies it | Medium |
| [KIVI](https://arxiv.org/abs/2402.02750) | 2024-02-05 | Asymmetric 2-bit KV quantization: per-channel K and per-token V | Alternative to uniform KV8/KV16; requires scale formats and new attention kernels | High after baseline |
| [Quest](https://arxiv.org/abs/2406.10774) | 2024-06-16 | Query-aware page selection from per-page key min/max | Reduce KV memory reads without deleting KV; requires page metadata and sparse kernels | Medium |
| [FlashInfer](https://arxiv.org/abs/2501.01005) | 2025-01-02 | Composable KV layouts, attention templates, load-balanced scheduling | Kernel/layout design reference; not a direct dependency | Medium |
| [Hold Onto That Thought](https://arxiv.org/abs/2512.12008) | 2025-12-12 | KV eviction evaluation on long reasoning | Demonstrates workload dependence and reasoning-length effects | High as evaluation guidance |
| [Speculative Decoding: Performance or Illusion?](https://arxiv.org/abs/2601.11580) | 2025-12-31 | Production-engine study of speculative decoding | Verification dominates; acceptance varies by position/request/dataset | High |
| [DFlash](https://arxiv.org/abs/2602.06036) | 2026-02-05 | Block-diffusion draft in one target-conditioned forward pass | Foundation for DFlash2; target feature taps and exact verification required | High |
| [TriAttention](https://arxiv.org/abs/2604.04921) | 2026-04-06 | Pre-RoPE query statistics and trigonometric key-importance scoring | Already isolated in PR #6; scorer parity gate remains open | High / separate |
| [Make Each Token Count](https://arxiv.org/abs/2605.09649) | 2026-05-10 | Learned global retention scores across layers and heads | Requires training/calibration and broader model validation | Low / research |
| [AsymCache / Multi-Segment Attention](https://arxiv.org/abs/2606.02964) | 2026-06-01 | Lossless KV offload/residency with non-contiguous segment attention | Important comparator to contiguous VMM; custom segmented attention likely costly | Medium / research |
| [CompressKV](https://arxiv.org/abs/2606.24467) | 2026-06-23 | Semantic retrieval heads and layer-wise budgets | Potential selector; offline head/layer calibration needed | Low / research |
| [HiKV](https://arxiv.org/abs/2607.22389) | 2026-07-24 | Token eviction plus element selection with specialized hardware sorting | Algorithmic inspiration; hardware co-design is not portable | Low |
| [Draft-Guided Eviction (DGE)](https://arxiv.org/abs/2609.33334) | 2026-09-27 | Delays pruning until answer trajectory signal exists | Useful timing-policy experiment after a reversible retention baseline | Medium |

A related non-arXiv systems paper is [vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention](https://doi.org/10.1145/3669940.3707256), published at ASPLOS 2025.

## KV memory mechanisms are orthogonal

- **Quantization** reduces bytes per retained K/V element.
- **Eviction/retention** chooses which token positions remain accessible.
- **Sparse attention** chooses which retained pages are read for a query.
- **Paging/residency** decides where exact KV data physically resides.
- **Virtual-memory growth** preserves contiguous virtual addresses while physical backing changes.
- **Prefix reuse** avoids recomputing already processed common prompt positions.

Do not combine these into one cache feature. Benchmark separately and combine only after each policy has isolated evidence.

### KIVI: asymmetric KV quantization

[KIVI](https://arxiv.org/abs/2402.02750) studies K/V distribution asymmetry and proposes per-channel K and per-token V quantization at 2 bits. The paper reports up to 2.6x peak-memory reduction and workload-specific throughput gains. These are not predictions for one-session RTX/V100 execution.

Local experiment: retain existing FP32/FP16/INT8 paths as references. Compare asymmetric K2/V2 only after exact packing, scales and dequantization are implemented. Measure scale overhead, decode bandwidth, quantization cost, end-to-end latency and reasoning quality. Memory reduction alone cannot make it default.

### Quest: query-aware sparse reads

[Quest](https://arxiv.org/abs/2406.10774) stores page-level K minima/maxima and ranks pages using the current query. Unlike eviction, it can preserve all KV content but selectively read pages.

Local experiment: after the KV block and attention contracts exist, compare page metadata/selection cost against dense reads. Batch-one decode may be dominated by selection/launch overhead; profile first.

### TriAttention: retention scoring

[TriAttention](https://arxiv.org/abs/2604.04921) estimates future key importance using calibrated pre-RoPE query statistics and RoPE distance structure, plus key-norm information. PR #6 contains a reference scorer, but GQA mapping, norm correction, phase, scaling, offset aggregation and upstream parity remain validation gates.

The current runtime stores post-RoPE K and uses contiguous row identity. A compacted cache must preserve original absolute positions separately from compact KV slots. Row index must not be reinterpreted as the token's original RoPE position.

### DGE: when to prune may matter as much as what to keep

[DGE](https://arxiv.org/abs/2609.33334) argues that prefill-time pruning happens before the answer trajectory exists. It delays eviction until after two answer tokens provide trajectory signal; the authors report near-full-cache LongBench quality on their evaluated backbones.

This is a hypothesis for llm.asm, not a guarantee. After basic reversible retention exists, compare full KV, recent-window, TriAttention, and identical selectors with immediate versus delayed pruning.

### AsymCache/MSA and vAttention

[AsymCache](https://arxiv.org/abs/2606.02964) combines non-contiguous segment reads, cache residency decisions and position-aware recomputation cost. Exact content is retained, but attention must support multiple segments.

[vAttention](https://doi.org/10.1145/3669940.3707256) reserves contiguous virtual address space and maps physical GPU memory dynamically through CUDA VMM APIs. It reports up to 1.23x versus specific PagedAttention-based baselines; do not project this to the current engine.

Local conclusion: evaluate contiguous VMM growth first because it may preserve current pointer arithmetic. MSA is a later alternative if host/offloaded KV is needed and non-contiguous attention beats recomputation/staging.

### Learned and hardware-co-designed retention

[Make Each Token Count](https://arxiv.org/abs/2605.09649) learns globally calibrated retention scores; [CompressKV](https://arxiv.org/abs/2606.24467) uses semantic retrieval heads and layer budgets; [HiKV](https://arxiv.org/abs/2607.22389) combines token and element selection with a specialized accelerator assumption.

These remain low-priority research candidates because they introduce training/calibration, model-specific head semantics or hardware assumptions not justified by the first implementation wave.

## Speculative decoding: optimize committed target work per second

[DFlash](https://arxiv.org/abs/2602.06036) uses a lightweight block-diffusion drafter conditioned on target features to propose several tokens in one forward pass. DFlash2 adds local dynamic convolutions and a predecessor-conditioned candidate selector; implementation details are described in the [pinned Speculators guide](https://github.com/vllm-project/speculators/blob/050f6a1c75b6debd9ed6b18d751a3e04585a6337/docs/user_guide/algorithms/dflash2.md).

Important DFlash2 constraints from that implementation:
- The draft backbone and target require a compatible feature/hidden-state contract.
- The selector starts from a verified anchor and walks a candidate path; it does not replace target verification.
- The documented implementation requires the full verifier vocabulary and rejects pruned draft vocabularies.
- DFlash, DFlash2, DSpark, EAGLE and MTP artifacts are not interchangeable.
- Greedy equivalence and probabilistic rejection-sampling correctness are distinct tests.

The [performance/illusion study](https://arxiv.org/abs/2601.11580), published in MLSys 2026, finds that target verification is a major cost and acceptance varies across positions, requests and datasets. Maximizing average acceptance is not the right objective.

Use:

    committed target tokens / (draft + selector + verifier + synchronization + KV update/rollback wall time)

Also record TTFT, per-token latency distribution, VRAM/RAM and task quality. Sweep fixed draft lengths before adding a controller.

## Reasoning-focused evaluation

[Hold Onto That Thought](https://arxiv.org/abs/2512.12008) shows eviction rankings change on reasoning workloads and aggressive cache reduction can lengthen reasoning traces. Evaluation must include:
- multi-step math and code reasoning with long decode tails;
- retrieval from early, middle and recent prompt sections;
- multi-turn tool traces and repeated context;
- answer quality and tool-call correctness;
- tokens generated, context retained, reasoning length and total wall time.

A short needle-in-a-haystack score is insufficient for a long-running agent.

## Limits of extrapolation

Paper speedups are hardware/workload dependent. Multi-tenant throughput may not improve one sequential agent. Smaller KV may increase recomputation or metadata cost. Exact offload may still be slower due to transfer. Approximate eviction can alter reasoning length. Draft acceptance is not net speedup if verification dominates.
