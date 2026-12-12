# Engram optimization and VIVERE knowledge-transfer research

**Snapshot:** 2026-12-05  
**Target architecture:** Qwen4-35B-A3B first. This document does not claim Engram support exists in llm.asm.

## 1. Research objective

Treat Engram as an independently versioned, quantized, cacheable, and testable model artifact. Optimize useful knowledge retention per byte, joule, and unit of inference latency.

Separate four dimensions:

1. **Precision:** numeric representation per value (BF16, Q8_0, Q5_1, IQ4_NL, experimental mixed formats).
2. **Logical capacity:** row count and representation width; changing these requires a compatible learned mapping or retraining.
3. **Physical storage:** file layout, sharding, compression, alignment and mmap behavior.
4. **Residency:** GPU hot set, host RAM, memory-mapped SSD, shared process cache, or remote replicated cache.

A small file does not guarantee low runtime memory or good lookup latency. Measure all four dimensions independently.

## 2. Artifact variants and compatibility

### Native precision variants

Start from the publisher's independent Qwen4 Engram files:
- BF16 reference.
- Q8_0 quality-oriented candidate.
- Q5_1 intermediate candidate.
- IQ4_NL compact candidate.

Do not assume all variants are interchangeable without checking exact model revision, tensor names, shapes, quant block layout and metadata. Keep a canonical source checksum and a manifest for every derived artifact.

### Capacity variants

A native Engram table cannot be made smaller by truncating rows or slicing dimensions. Valid research approaches include:
- learned row clustering/codebooks with a compatible lookup mapping;
- importance/frequency-aware pruning with an explicit remapping and collision analysis;
- teacher/student distillation into a smaller target-compatible table;
- auxiliary side tables with a defined lookup/gating mechanism;
- hierarchical hot/common and cold/rare partitions, provided all lookups preserve semantics.

First implement storage and residency optimization. Capacity-changing experiments are high-risk and must be separate artifacts.

### Residency and cache variants

Test:
- full GPU-resident table;
- GPU hot-row cache backed by pinned host memory;
- GPU cache backed by pageable host memory;
- host RAM / mmap only;
- SSD mmap with prefetch;
- multiple inference processes sharing a read-only host mapping;
- multiple GPUs with per-device hot caches over a shared host backing store;
- multi-node regional cache replication (later only).

Record row-request distributions, hit/miss rates, bytes moved, PCIe transfer latency, page faults, TLB pressure, random I/O, synchronization stalls and total tokens/sec. Remote per-token row fetch is presumed too expensive until measured; use prefetch/batching/replication rather than synchronous network access on the decode critical path.

## 3. VIVERE integration model

[VIVERE](https://github.com/aliasfoxkde/VIVERE) is an optional upstream knowledge-extraction and synthesis producer. llm.asm should not link to VIVERE at build time. Define a stable interchange contract:

- VIVERE exports provenance-bearing normalized claims, evidence references, confidence, entities/relations, contradictions and source model metadata.
- An offline trainer converts those records into target-tokenizer-aligned prompts, expected outputs, teacher logits/hidden-state targets when available, and validation splits.
- A Qwen4-specific trainer learns a Qwen4-compatible Engram or auxiliary table.
- llm.asm loads only a validated, signed/hashed, architecture-compatible runtime artifact.

VIVERE's extracted fact records are not Engram rows. Engram's hash/indexing and value representations are trained components. The integration is via training examples and teacher signals, not direct database insertion.

### Proposed VIVERE export schema (conceptual)

Each record should include:
- stable record ID;
- canonical claim and normalized entity/relation;
- evidence/source URIs and exact source spans where licensing permits;
- confidence and verification status;
- language/domain tags;
- teacher model name, immutable revision and quantization;
- extraction prompt/pipeline version;
- contradiction links and supersession metadata;
- timestamps and data license/usage rights;
- privacy classification and redaction state.

Do not ingest raw user conversations, secrets, private repository content, or unlicensed datasets by default.

### Training strategies

**A. Teacher distillation**
- Use Qwen3.8 and other permitted teacher models to generate answers/logits/representations for controlled knowledge probes.
- Train a Qwen4-shaped Engram student against Qwen4 target activations/logits.
- Preserve the base Qwen4 model as frozen reference.
- Compare Engram-only, adapter-only and combined variants.

**B. VIVERE knowledge augmentation**
- Normalize and deduplicate claims.
- Generate target-tokenizer-aligned question/answer and contextual retrieval examples.
- Train a compatible auxiliary table or native table adaptation.
- Measure knowledge injection and interference.

**C. Domain-specific tables**
- Produce programming, mathematics/science, documentation and multilingual variants.
- Compare one universal artifact against domain-specialized artifacts.
- Evaluate switching only at request boundaries initially; never hot-swap a table while its lookup cache or target state may refer to a different revision.

## 4. Qwen3.8 -> Qwen4 transfer

Qwen3.8's published Engram has approximately 320,001,536 rows × 160 dimensions; Qwen4 has approximately 160,003,584 × 128. Tokenizer, hash, indexing and trained projection compatibility also need explicit proof.

Invalid shortcuts:
- copying the raw file;
- replacing Qwen4's file with Qwen3.8's;
- taking the first N rows;
- truncating dimensions;
- reinterpreting the same bytes as Qwen4 values.

Valid research hypotheses:
1. **Behavioral distillation:** Qwen3.8 supplies teacher answers or soft targets for knowledge probes; train Qwen4-compatible table.
2. **Representation alignment:** learn a mapping only if aligned tokens/context and representation semantics are available; compare against direct distillation.
3. **Auxiliary table:** add a new table and explicitly trained gate/indexer; requires architecture modification.
4. **Larger native table:** change Qwen4 architecture and train/fine-tune; exploratory and expensive.

First prove whether transfer beats Qwen4 baseline on held-out probes without degrading general reasoning or task completion.

## 5. Experimental matrix

| Dimension | Variants | Required measures |
|---|---|---|
| Precision | BF16, Q8_0, Q5_1, IQ4_NL | KLD, logits/top-1, task scores, bytes |
| Capacity | 100%, 75%, 50%, 25% only after learned remapping | accuracy vs bytes, collision rate |
| Residency | GPU, RAM, mmap, SSD, hybrid | lookup p50/p95, hit rate, page faults |
| Cache policy | LRU, LFU, frequency+recency, learned importance | hit rate, transfer bytes, end-to-end speed |
| Layout | row-major, tiled/sharded, compressed blocks | random lookup latency, bandwidth |
| Source | native Qwen4, Qwen3.8 teacher, VIVERE, mixed | factual precision/recall, contradiction rate |
| Specialization | universal, code, math/science, docs, multilingual | in-domain gain and out-of-domain regression |
| Update | full rebuild, append/sidecar, replace artifact | load/update time, compatibility, correctness |

Frequency is not semantic importance. Test high-frequency and high-importance rows separately; do not assume a popularity-based precision policy is safe.

## 6. Correctness and safety gates

- Preserve an untouched native Qwen4 checkpoint and native Engram reference.
- Keep teacher data and student evaluation splits disjoint.
- Evaluate false facts, contradictions, stale claims, adversarial prompt injection in source text, and knowledge contamination.
- Keep provenance so a fact can be traced to source/teacher/pipeline.
- Add a removal/supersession workflow for bad claims.
- Verify artifact hashes, model revision, tokenizer hash, table dimensions, hash algorithm/version, quantization and training provenance before loading.
- Fail closed on incompatible artifacts; never silently fall back to a different table.
- Report KLD/perplexity as supporting metrics, not substitutes for factual/task evaluation.

## 7. Suggested implementation order

1. Engram reference inventory and manifest only.
2. Reference lookup test and baseline quality suite.
3. Independent sidecar loader for native precision variants.
4. Host mmap and bounded cache prototype.
5. GPU hot-row cache and asynchronous prefetch.
6. Multi-process read-only sharing.
7. VIVERE export schema and data validation tool.
8. Teacher distillation prototype using Qwen3.8.
9. Domain specialization ablation.
10. Capacity reduction only after transfer baseline and lookup telemetry.

## 7. Retrieval-path optimization: native Engram vs semantic knowledge

Do not treat native Qwen Engram/PLE as a generic vector database. It derives deterministic row addresses from token n-grams. Adding ANN navigation before this direct lookup would normally add work. Optimize batching/coalescing of known row IDs, shard/page locality, prefetch, GPU hot-row cache, host/mmap backing, pinned staging and fused dequant/projection while preserving reference hash/index semantics.

VIVERE claims/evidence are a separate semantic store. A candidate path is metadata/entity filtering, BM25/lexical narrowing, IVF/HNSW/DiskANN-style coarse navigation where corpus size justifies it, exact vector reranking, then provenance/contradiction/freshness resolution. Keep exact search as the oracle; on small corpora it may be faster and has exact recall.

Measure lookup recall/precision, evidence correctness, latency p50/p95/p99, candidate count, cache hit rate, page faults, bytes moved, RSS/VRAM and end-to-end target tokens/tasks avoided. Never equate a nearest-neighbor score or teacher agreement with verified truth. See [retrieval optimization research](../research/2026-12-engram-vivere-retrieval-optimization.md) and [VIVERE audit caveats](../audits/2026-11-29-vivere-audit-summary.md).

## References

- [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- [NVIDIA NeMo Qwen3.8 coverage](https://docs.nvidia.com/nemo/automodel/nightly/model-coverage/large-language-models/qwen/Qwen3.8-Flash-Next)
- [Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4)
- [Qwen4 Engram implementation](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main)
- [VIVERE repository](https://github.com/aliasfoxkde/VIVERE)
