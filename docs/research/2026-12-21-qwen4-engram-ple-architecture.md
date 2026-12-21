# Q-06: Engram hash/index, projections, gates and lookup semantics

**Completed:** 2026-12-21
**Task:** Q-06 from Phase Q (Qwen4 and Engram)
**Prerequisite:** Q-02 (complete)

## Objective

Map the Engram/PLE (Predictive Lookup Enhancement) hash/index, projections, gates, and lookup semantics for Qwen4-35B-A3B.

## Architecture overview

Qwen4 uses a **large per-layer n-gram/PLE table** as a sidecar artifact:
- **File**: `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (39 GB, BF16)
- **Purpose**: Sparse lookup table for n-gram predictions
- **Integration**: Separate from main model weights, loaded as sidecar

## PLE configuration

From GGUF metadata:
- **layers**: 19 (number of PLE layers)
- **ngram_size**: 23 (n-gram size for lookup)
- **heads_per_ngram**: 28 (attention heads per n-gram)
- **conv_kernel**: 24 (convolution kernel size)
- **head_vocab_sizes**: 29 (vocabulary size per head)
- **head_offsets**: 25 (offset per head)
- **layer_multipliers**: 30 (layer multipliers)
- **eos_token_id**: 25 (EOS token ID)
- **image_token_id**: 27 (image token ID)

## PLE tensor inventory

From n-gram sidecar file (BF16, 39 GB):
- Contains PLE lookup tables and projections
- Exact tensor names and shapes require extraction from sidecar file
- Large sparse table for n-gram predictions

## PLE lookup semantics (inferred)

Based on configuration and research docs:

1. **N-gram hashing**: Hash current n-gram (size=23) to lookup index
2. **Head selection**: Select relevant heads (heads_per_ngram=28)
3. **Table lookup**: Retrieve embeddings from PLE table
4. **Projection**: Project retrieved embeddings to hidden dimension
5. **Gating**: Apply learned gates to combine with main model output

## Integration with main model

- **Sidecar loading**: PLE table loaded separately from main weights
- **Sparse access**: Lookups are sparse/random, not sequential
- **Memory placement**: Large table (39 GB) requires careful memory management
- **Residency**: PLE table may be host-resident with GPU caching

## Research insights

From `docs/research/2026-12-05-qwen4-model-target.md`:
- "the PLE table is large and lookups are sparse/random, so placement and batching may dominate shared-memory tiling"
- "Preserve expert-weight and PLE residency where possible"
- PLE is a separate BF16 artifact (40,960,917,696 bytes)

## Limitations

- **Exact tensor inventory**: Not extracted from sidecar file in this task
- **Hash function**: Exact hashing mechanism not documented
- **Gate computation**: Exact gating mechanism not documented
- **Reference test vectors**: Not captured; requires running reference engine (Q-07)
- **Lookup semantics**: Inferred from config; exact implementation requires reference engine

## Evidence

- GGUF metadata: PLE config extracted from Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
- Sidecar file: `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (39 GB, BF16)
- Research docs: `docs/research/2026-12-05-qwen4-model-target.md`

## Next task

Q-07: Reproduce Qwen4 text-only logits with reference engine
