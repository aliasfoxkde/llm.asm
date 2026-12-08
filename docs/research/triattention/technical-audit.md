# TriAttention technical audit

Date: 2026-12-08

## Executive assessment

TriAttention is worth prototyping in llm.asm. It directly targets a major cost in long-running single-agent sessions: the cost and memory footprint of attending to an ever-growing KV cache. The method is especially relevant to a workflow that repeatedly reads source files, documents, tool output, and accumulated project context.

It is not a drop-in attention kernel, lossless compression, or a replacement for KV quantization. It is a model-informed KV eviction/compaction policy. The normal dense attention kernel still runs, but over a smaller retained set of key/value rows.

Recommendation: implement the math as a separate reference, calibrate a supported dense Qwen3 model, validate its quality on real agent workloads, then build an opt-in runtime integration only after absolute position, cache slots, prefix reuse, snapshot semantics, and physical memory reclamation have been designed.

## Paper and claims

Paper: Weian Mao et al., "TriAttention: Efficient Long Reasoning with Trigonometric KV Compression", ICML 2026, PMLR 306, pages 86458–86477.

- Official paper: https://proceedings.mlr.press/v306/mao26e.html
- arXiv: https://arxiv.org/abs/2604.04921
- Project: https://weianmao.github.io/tri-attention-project-page/
- Code: https://github.com/WeianMao/triattention

The paper's central observation is that many pre-RoPE query/key frequency components cluster around stable non-zero centers. RoPE rotates vectors as a function of position; the pre-RoPE centers therefore provide a way to estimate future attention preference as a function of query-key distance. The paper combines a trigonometric score with a norm correction, then periodically retains the highest-scoring KV entries.

The published AIME25 headline is 2.5x throughput or 10.7x KV-memory reduction at matched accuracy in the paper's selected configurations. These are benchmark/configuration-specific results, not expected llm.asm speedups. The paper's throughput test used an A100 80GB, maximum batch size, and a 16K-token decode evaluation. Its reported result cannot be directly projected onto batch-one RTX 5060 Ti or V100 inference.

At the same KV budget, the paper's own table still shows quality loss against full attention on some harder tasks. For Qwen3-8B AIME25, Full Attention is 40.8 and TriAttention is 32.9 at the shared 2048-token comparison budget. The matched-accuracy headline uses a different selected budget. Therefore this must be evaluated as an accuracy/latency/memory tradeoff, not advertised as equivalent full attention.

The paper also includes an agentic OpenClaw example on an RTX 4090 with Qwen3-32B AWQ INT4. A 15K-plus initial prompt and repeated document-reading turns exhausted the full-attention setup but completed under TriAttention. This is a compelling use case analogue, but it is a single deployment demonstration, not proof that all agent tasks preserve recall.

## Algorithmic contract

For each query head and frequency component, calibration records:

- mean complex pre-RoPE query: E[q_f]
- mean query magnitude: E[|q_f|]
- the model's RoPE frequency/scaling configuration

The key cache stores post-RoPE K. Since position is baked into each cached key, the runtime can combine the calibrated query center with each stored key and evaluate candidate future query positions.

The trigonometric component is:

    S_trig(k, delta) = sum_f |E[q_f]| * |k_f| * cos(omega_f * delta + phase_f)

The complementary norm component is:

    S_norm(k) = sum_f (E[|q_f|] - |E[q_f]|) * |k_f|

The combined score is evaluated over logarithmically spaced future offsets and averaged. The paper's default offset set is {1, 2, 4, ..., 65536}.

For GQA, a KV head is shared by multiple query heads. Do not average query-head statistics and treat the average as the score. The paper's normalize-then-aggregate method calculates each query head's token scores, z-score normalizes within each query head across candidate tokens, then aggregates the query-head group with a maximum. This preserves a token that any query head in the group considers important.

The paper's default pruning interval is 128 generated tokens. At the interval boundary, when the cache exceeds its budget, the runtime scores the evictable entries, selects the top-B set, and compacts K and V together. A recent window and any protected prefix must be considered explicitly.

## Upstream code audit

The upstream repository is Apache-2.0 licensed. Its implementation is a research integration with multiple serving backends, not a portable C/PTX component.

Relevant code:
- scripts/calibrate.py: Hugging Face model load and hooks to capture Q projection output before RoPE, including optional QK norm; computes per-head complex means and mean magnitudes.
- triattention/vllm/core/scoring.py: Python dispatch to PyTorch or Triton scoring.
- triattention/vllm/core/kernels/triton_scoring.py: Triton implementation of the frequency-domain score.
- triattention/vllm/core/compressor.py: score, normalize, protect recent window, TopK, gather selected K/V.
- triattention/vllm/core/state.py: compression interval and cache-length tracking.
- triattention/vllm/runtime/selector_hf.py: Hugging Face-aligned scoring semantics and GQA mapping.
- triattention/vllm/runtime/kv_compaction.py: vLLM paged-cache row gather/reorder operations.
- triattention/vllm/runtime/selection_planner.py and runner_compression_actions.py: scheduler/worker bridge and compression action execution.

The vLLM integration depends on scheduler, worker, block-table, and runtime internals. Do not copy the integration wholesale. Extract the mathematical contract and independently implement the parts appropriate to llm.asm.

The newer TensorRT-LLM guide describes a separate integration that preserves the prompt prefix, compresses the decode suffix, uses TensorRT's KVCacheManagerV2, and currently specifies SM100/SM103 GPUs. That hardware support statement applies to that TensorRT implementation, not to the underlying mathematical method. It is not a usable path for the project's RTX 5060 Ti or V100 target. See https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/kv_cache_compression/triattention.md.

## Fit to llm.asm

The current standard dense Qwen3 path stores post-RoPE K and V in a contiguous per-layer/per-KV-head cache. That is a good mathematical starting point: TriAttention scoring consumes post-RoPE K, and the normal dense attention kernel can attend over retained rows.

However, the current runtime uses the token's absolute position as the cache row index and as the RoPE position. This must be split before compaction:
- absolute_position: monotonically increasing position used to compute Q RoPE.
- kv_slot / kv_len: compact storage index and count used to write/read the retained cache.

If a retained K row is moved from its original slot to a compact slot, its already-applied RoPE rotation must remain unchanged. Future Q must continue using its original absolute position. For standard RoPE attention without an additional relative-position bias, dense dot products can then run over the compact rows; preserve original token positions as metadata for audit, restore, and correctness checks.

The current GPU cache is allocated to the engine's maximum context. Compacting entries within that allocation reduces attention work but does not, by itself, return VRAM. Genuine memory reduction requires a bounded allocation or a physical memory/block-reclamation strategy. The CPU and GPU implementations must share the same cache-slot and absolute-position semantics.

## Major risks

1. Position/slot conflation: wrong RoPE positions or cache indexing corrupt attention.
2. Prefix policy: preserving all prefill tokens limits savings; pruning prompt tokens changes semantics and must be explicitly tested.
3. Cache allocation: row movement without physical reclamation does not deliver memory reduction.
4. Prefix reuse: the current engine's longest-common-prefix cache assumes dense token-prefix KV. A pruned cache no longer corresponds one-to-one with the full prompt token list.
5. Snapshot format: current ASKV snapshots assume cached token IDs and KV rows share a contiguous prefix. Pruned snapshots need a versioned manifest and retained-token mapping.
6. Calibration mismatch: stats must match model weights, layer/head shapes, QK norm, RoPE theta/scaling, and head layout.
7. GQA: query heads sharing a KV head require normalize-then-max aggregation.
8. KV quantization: KV8/KV16 are separate optimizations. Any score computed from quantized K must include the row's quantization scale and be validated against a float32 reference.
9. Scoring overhead: scoring/TopK/compaction cost can outweigh decode savings at short context or small batches.
10. Quality: retrieval, code references, older tool output, and rare facts may be evicted. Agent-specific recall must be measured.

## Source references

- PMLR paper and headline claims: https://proceedings.mlr.press/v306/mao26e.html
- Paper equations, GQA selection, pruning cadence, results and agent deployment: https://arxiv.org/abs/2604.04921
- Upstream implementation and license: https://github.com/WeianMao/triattention
- TensorRT integration/support constraints: https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/kv_cache_compression/triattention.md
- llm.asm code inspected: shared/transformer.asm, shared/gpu.asm, shared/kernels.ptx, 01-qwen3-inference/serve.asm, 01-qwen3-inference/GPU.md
