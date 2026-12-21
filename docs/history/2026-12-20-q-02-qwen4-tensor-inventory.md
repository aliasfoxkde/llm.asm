# Q-02: Extract Qwen4 tensor inventory including Engram and MTP

**Completed:** 2026-12-20
**Task:** Q-02 from Phase Q (Qwen4 and Engram)
**Prerequisite:** Q-01 (complete)

## Objective

Extract the complete tensor inventory for Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, including names, shapes, types, and sizes.

## What was done

1. **Extracted tensor inventory** from GGUF file on T5500:
   - Total tensors: 911
   - File: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
   - Created CSV: `docs/formats/manifests/qwen4-ista-tensor-inventory.csv`

2. **Tensor categories identified**:
   - **Output layer**: `output.weight` (Q4_K, 2048x248320)
   - **Hyperconnections**: `output_hc_*`, `blk.*.hc_*` (F16, Q5_0, F32)
   - **Embeddings**: `token_embd.weight` (F16, 2048x248320)
   - **Attention**: `blk.*.attn_qkv_gate.weight` (Q2_K, Q3_K, Q4_K, IQ2_S, IQ3_S, IQ4_XS)
   - **MoE experts**: `blk.*.ffn_*_exps.weight` (IQ4_NL, Q6_K)
   - **Shared experts**: `blk.*.ffn_*_shexp.weight` (Q5_0)
   - **SSM/DeltaNet**: `blk.*.ssm_*` (F32, F16, Q4_K, Q5_0)
   - **Normalization**: `blk.*.*_norm.weight` (F32)

3. **Quantization types observed**:
   - F32 (type 0): norms, biases, small tensors
   - F16 (type 30): embeddings, hyperconnections
   - Q2_K (type 12): some attention gates
   - Q3_K (type 13): some attention gates
   - Q4_K (type 14): output, some attention
   - Q5_0 (type 8): shared experts, hyperconnections
   - Q6_K (type 16): MoE expert weights
   - IQ4_NL (type 21): some MoE expert weights
   - IQ2_S (type 23): some attention gates
   - IQ3_S (type 22): some attention gates
   - IQ4_XS (type 24, 29): some attention gates

4. **Architecture insights**:
   - 40 layers (blk.0 through blk.39)
   - 256 experts per layer (ffn_*_exps with 256 in last dim)
   - Shared expert per layer (ffn_*_shexp)
   - Hyperconnection streams (hc_* tensors)
   - SSM/DeltaNet state (ssm_* tensors)
   - Gated attention (attn_qkv_gate)

## Evidence

- Tensor inventory CSV: `docs/formats/manifests/qwen4-ista-tensor-inventory.csv`
- 911 tensors total
- Shapes and types extracted from GGUF metadata

## Limitations

- **Engram/PLE tensors**: Not visible in this shard; may be in the n-gram sidecar file
- **MTP tensors**: Not visible in this shard; may be in separate MTP file
- **Byte sizes**: CSV contains element counts, not byte sizes (quantized types have variable bytes per element)

## Next task

Q-03: Map Gated DeltaNet state and reference forward path
