# Q-04: QSA/indexer and attention path

**Completed:** 2026-12-21
**Task:** Q-04 from Phase Q (Phase Q - Qwen4 and Engram)
**Prerequisite:** Q-02 (complete)

## Objective

Map the Qwen Sparse Attention (QSA) indexer and attention path for Qwen4-35B-A3B.

## Architecture overview

Qwen4 uses **Qwen Sparse Attention (QSA)** in 10 of 40 layers (every 4th layer: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39). The remaining 30 layers use Gated DeltaNet (GDN).

## QSA configuration

From GGUF metadata:
- **head_count**: 29 (number of attention heads)
- **head_count_kv**: 32 (number of key/value heads - grouped query attention)
- **key_length**: 29 (key dimension per head)
- **value_length**: 31 (value dimension per head)
- **full_attention_interval**: 32 (interval for full attention layers)
- **indexer.head_count**: 37 (indexer heads for sparse selection)
- **indexer.key_length**: 37 (indexer key dimension)
- **indexer.top_k**: 32 (top-k selection for sparse attention)
- **compress_ratios**: 34 (compression ratio for KV cache)
- **recurrent_layers**: 35 (number of recurrent/GDN layers)

## QSA tensor inventory

From Q-02 tensor inventory, QSA layers (e.g., blk.3) contain:
- `blk.{i}.attn_q.weight`: shape [2048, 8192], type IQ2_S (query projection)
- `blk.{i}.attn_k.weight`: shape [2048, 512], type F16 (key projection)
- `blk.{i}.attn_v.weight`: shape [2048, 512], type F16 (value projection)
- `blk.{i}.attn_output.weight`: shape [4096, 2048], type Q3_K (output projection)
- `blk.{i}.attn_q_norm.weight`: shape [256], type F32 (query normalization)
- `blk.{i}.attn_k_norm.weight`: shape [256], type F32 (key normalization)

## GDN vs QSA tensor patterns

**GDN layers** (blk.0, 1, 2, 4, 5, 6, ...):
- `attn_qkv_gate.weight`: shape [2048, 12288] (fused QKV gate projection)
- No separate Q/K/V projections
- Uses SSM tensors for recurrent state

**QSA layers** (blk.3, 7, 11, ...):
- Separate `attn_q`, `attn_k`, `attn_v` projections
- No `attn_qkv_gate` tensor
- Uses standard attention with KV cache

## QSA forward path (inferred from tensor shapes)

```
Input: hidden_state [batch, seq_len, 2048]

1. Query projection:
   q = linear_q(hidden_state) -> [batch, seq_len, 8192]
   q = rms_norm(q, dim=256)

2. Key/Value projections:
   k = linear_k(hidden_state) -> [batch, seq_len, 512]
   v = linear_v(hidden_state) -> [batch, seq_len, 512]
   k = rms_norm(k, dim=256)

3. Sparse attention (QSA):
   - Indexer selects top-k (k=32) relevant positions
   - Compute attention scores for selected positions only
   - Apply softmax and weighted sum of values

4. Output projection:
   output = linear_output(attn_result) -> [batch, seq_len, 2048]

Output: hidden_state [batch, seq_len, 2048]
```

## Sparse attention mechanism

QSA uses an **indexer** to select relevant positions:
- **Indexer heads**: 37 heads for scoring
- **Indexer key length**: 37 dimensions
- **Top-k**: 32 positions selected per query
- **Compression**: KV cache compressed with ratio 34

This enables efficient long-context processing by attending to a sparse subset of positions rather than all positions.

## Integration with hyperconnections

QSA output feeds into the hyperconnection system:
- `blk.{i}.hc_attn_*`: attention stream hyperconnections
- Four residual streams with learned gates

## State semantics

- **KV cache**: Standard attention KV cache (unlike GDN's recurrent state)
- **Sparse selection**: Indexer maintains selection scores
- **Compression**: KV cache compressed for memory efficiency

## Limitations

- **Exact indexer implementation**: Inferred from metadata; exact scoring mechanism not documented
- **Compression details**: Exact compression algorithm not specified
- **Reference traces**: Not captured; requires running reference engine (Q-07)
- **Indexer training**: How indexer is trained not documented

## Evidence

- Tensor inventory: `docs/formats/manifests/qwen4-ista-tensor-inventory.csv`
- GGUF metadata: Attention config extracted from Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
- Research docs: `docs/research/2026-12-05-qwen4-model-target.md`

## Next task

Q-05: Map MoE router/top-k/shared expert behavior
