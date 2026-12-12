# Engram addressing, semantic retrieval and VIVERE knowledge overlays

**Status:** Research proposal; no new Engram retrieval or knowledge overlay is implemented.  
**Primary distinction:** Qwen's native n-gram Engram/PLE addressing is not the same retrieval problem as semantic search over VIVERE records.

## 1. Two separate memory paths

### A. Native Qwen Engram / PLE

Qwen Engram uses token n-gram-derived deterministic indices into a learned table. The runtime already knows lookup addresses from the token sequence. Introducing a vector-search stage before those direct row lookups would usually add unnecessary query work and weaken the direct-addressing advantage.

Optimize the address-to-row path itself:
- batch and deduplicate row IDs when trained semantics allow it;
- coalesce accesses by shard/page/cache line and sort or bucket requests without changing logical output order;
- prefetch likely rows using available token-window knowledge;
- build a bounded GPU hot-row cache over host-resident or mmap backing;
- use pinned host staging only where transfer overlap beats pinning/synchronization cost;
- improve alignment, block layout, hash metadata locality and projection fusion;
- fuse quantized row decode/dequantization with projection where numerically valid;
- keep exact hash/index and collision semantics from the reference implementation.

Measure row requests/token, unique rows, cache hit rate, bytes transferred, page faults, TLB pressure, warp divergence, gather latency, projection time and end-to-end target latency. Frequency is not semantic importance; use frequency for residency, not deletion.

### B. VIVERE semantic knowledge retrieval

VIVERE-derived claims and provenance-rich records need semantic/structured retrieval. Here a precomputed path is valuable because the query does not directly contain an exact n-gram row address.

Coarse-to-fine pipeline:
1. Normalize/classify: derive entities, dates, domain, language and typed query intent.
2. Exact/lexical filter: IDs, tags, metadata, BM25/keyword and exact phrase indexes.
3. Coarse vector navigation: IVF partitions, HNSW graph or DiskANN-style navigation.
4. Exact rerank: compute full-precision similarity and evidence/metadata relevance on the candidate set.
5. Evidence resolution: retain provenance, contradictions, freshness and verification state; abstain when evidence is insufficient.
6. Optional context packing: compress only after retrieval selection, with source IDs and raw-record fallback.

Compare ANN against exact GPU/CPU vector search at actual corpus sizes. ANN construction, memory, quantization and recall trade against lookup latency. For a small dataset, brute-force exact search can beat index traversal. A nearest vector match is not verified knowledge.

## 2. Index candidates

| Method | Strength | Cost/risk | Initial experiment |
|---|---|---|---|
| Exact scan/GPU search | Exact recall, simple oracle | O(N) distance work | Quality baseline; may win for small N |
| BM25/inverted index | Strong lexical and entity hits | Semantic mismatch | First-stage narrowing |
| IVF/coarse quantizer | Bounded partition search | Recall depends on probes/centroids | Sweep centroid count and nprobe |
| HNSW | Fast graph navigation on RAM-resident corpora | Graph memory and update complexity | Compare p95 and memory with IVF/exact |
| DiskANN/Vamana-like | Large graph retrieval under RAM constraints | SSD random-I/O complexity | Only when corpus exceeds RAM |
| Quantized vectors | Smaller index and lower bandwidth | Approximation may reduce recall | Exact rerank on original vectors |
| Metadata + vector hierarchy | Filters can shrink search space | Bad filters can hide relevant evidence | Measure filter-induced recall loss |

An optimal retrieval path is a data-structure/hardware co-design problem: branch factor, cache-line locality, NUMA placement, graph/vector layout, page faults, filter selectivity, rerank cost and GPU utilization matter.

## 3. VIVERE is a producer, not a truth oracle

The VIVERE audit records multi-model extraction as the achieved primary milestone. It distinguishes extraction from downstream deduplication, synthesis/reconciliation, independent verification, retrieval efficacy and student-transfer benefit, which were not demonstrated end to end in the audited snapshot. Its hidden-state reconstruction metrics do not prove factual retention, and one student-transfer experiment was a null result.

Use explicit knowledge states: extracted, normalized, corroborated, contested, verified, retracted and superseded. Model agreement is not sufficient verification. Preserve source, model revision, extraction pipeline, timestamp, source spans/URLs where permitted, license, privacy classification and validation method.

Textual claims and hidden-state/card representations are distinct products:
- textual claims can provide tokenizer-aligned Q/A/knowledge supervision after verification and deduplication;
- hidden-state traces support representation/distillation only when layer, position, tokenizer, model revision and architecture alignment are preserved;
- lossy rank-r cards must not silently replace full-fidelity training activations.

## 4. Knowledge overlay strategy

Do not write VIVERE fact records directly into pretrained Qwen Engram files. Hashing, tokenization, projections, gates, row count and representations are trained architecture components.

Preferred progression:
1. Build provenance-validated semantic store over VIVERE exports.
2. Benchmark retrieval independently against exact search.
3. Generate target-tokenizer-aligned knowledge probes and evidence-conditioned training examples.
4. Train a separate Qwen4-compatible auxiliary table or adapter/gated overlay.
5. Evaluate native Qwen4, retrieval-only, adapter-only, overlay-only and combined variants.
6. Consider smaller Engram-compatible distillation only with learned remapping and held-out quality tests.

Keep native Qwen4 Engram immutable. Sidecar manifest pins target, tokenizer, hash/index method, projection/gating, dimensions, quantization, source artifacts and training provenance.

## 5. Benchmarks

Retrieval: recall@1/5/10/20, precision@k, nDCG, MRR, evidence attribution precision, contradiction recall, stale-claim detection.

Systems: search p50/p95/p99, candidate count, index build/update time, RSS/VRAM, bytes read, page faults, cache hit rate, transfer bytes and energy/query.

End-to-end: answer accuracy, evidence correctness, abstention rate, target tokens avoided, prefill tokens avoided, task success and latency.

Ablations: exact vs BM25 vs IVF vs HNSW vs DiskANN; filter-first; quantized vs full precision index; rerank; warm/cold cache; RAM vs SSD; retrieval+OpenCodifier vs model-only.

## 6. References

- [HNSW](https://arxiv.org/abs/1603.09320).
- [DiskANN](https://www.microsoft.com/en-us/research/publication/diskann-fast-accurate-billion-point-nearest-neighbor-search-on-a-single-node/).
- [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
- [VIVERE repository](https://github.com/aliasfoxkde/VIVERE).
- [VIVERE revised audit summary](../audits/2026-11-29-vivere-audit-summary.md).
