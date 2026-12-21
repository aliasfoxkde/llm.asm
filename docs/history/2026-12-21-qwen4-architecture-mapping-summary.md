# Qwen4 Architecture Mapping Summary (Q-01 through Q-06)

**Completed:** 2026-12-21
**Phase:** Q (Qwen4 and Engram)
**Tasks:** Q-01 through Q-06

## Overview

Successfully mapped the Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS architecture through systematic analysis of GGUF metadata, tensor inventory, and research documentation.

## Completed tasks

### Q-01: Freeze model card, config, tokenizer and checkpoint revision
- **Evidence:** `docs/formats/manifests/qwen4-ista-gsq-rco-iq3-xxs.json`
- Model: ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF @ revision 59927ab1
- Quantization: IQ2_XXS (file_type 17)
- Tokenizer and chat template hashes extracted from GGUF metadata

### Q-02: Extract tensor inventory
- **Evidence:** `docs/formats/manifests/qwen4-ista-tensor-inventory.csv`
- 911 tensors total
- Categories: attention, MoE experts, shared experts, SSM/DeltaNet, hyperconnections
- Quantization types: F32, F16, Q2_K, Q3_K, Q4_K, Q5_0, Q6_K, IQ4_NL, IQ2_S, IQ3_S, IQ4_XS

### Q-03: Map Gated DeltaNet state and reference forward path
- **Evidence:** `docs/research/2026-12-21-qwen4-deltanet-architecture.md`
- 30 GDN layers, 10 QSA layers (pattern: 3 GDN + 1 QSA)
- SSM config: conv_kernel=4, state_size=32, group_count=4, time_step_rank=8, inner_size=32
- Forward path: projection → convolution → recurrent state update → normalization → output projection

### Q-04: Map QSA/indexer and attention path
- **Evidence:** `docs/research/2026-12-21-qwen4-qsa-attention-architecture.md`
- QSA config: head_count=29, head_count_kv=32, key_length=29, value_length=31
- Indexer: head_count=37, key_length=37, top_k=32
- Sparse attention: indexer selects top-k=32 positions, KV cache compression ratio=34

### Q-05: Map MoE router/top-k/shared expert behavior
- **Evidence:** `docs/research/2026-12-21-qwen4-moe-router-architecture.md`
- 256 routed experts per layer, top-8 selection
- Shared expert: 1 per layer (Q5_0)
- Sparsity: 8/256 = 3.125% of routed experts active per token

### Q-06: Map Engram/PLE hash/index, projections, gates and lookup semantics
- **Evidence:** `docs/research/2026-12-21-qwen4-engram-ple-architecture.md`
- PLE sidecar: ngram/Qwen4-35B-A3B-ngram-BF16.gguf (39 GB, BF16)
- PLE config: layers=19, ngram_size=23, heads_per_ngram=28, conv_kernel=24
- N-gram tensor: per_layer_token_embd.weight [128, 160003584] (F16)

## Architecture summary

**Model:** Qwen4-35B-A3B (35B total parameters, ~3B active per token)

**Layer structure:**
- 40 decoder layers total
- 30 Gated DeltaNet layers (recurrent state, no KV cache)
- 10 Qwen Sparse Attention layers (KV cache, sparse selection)
- Pattern: 3 GDN + 1 QSA (repeated)

**MoE structure:**
- 256 routed experts per layer
- Top-8 selection per token
- 1 shared expert per layer (always active)
- Expert FFN length: 512

**Attention structure:**
- GDN: fused QKV gate projection, recurrent state (32 dims)
- QSA: separate Q/K/V projections, sparse attention with indexer (top-k=32)

**Hyperconnections:**
- 4 residual streams with learned gates
- Attention stream: hc_attn_*
- FFN stream: hc_ffn_*

**PLE/Engram:**
- Separate 39 GB BF16 sidecar
- 19 PLE layers
- N-gram size: 23
- Sparse lookup table for n-gram predictions

## Limitations

- **Reference engine execution:** Q-07 requires running reference engine to capture logits; not performed in this session
- **Exact implementations:** Forward paths inferred from tensor shapes and metadata; exact implementations require reference engine
- **Engram tensor inventory:** Not extracted from sidecar file in this session
- **Reference traces:** Not captured; requires Q-07

## Next task

**Q-07:** Reproduce Qwen4 text-only logits with reference engine

This requires:
1. Running upstream llama.cpp reference engine on T5500
2. Capturing logits for text-only prompts
3. Computing KLD/parity metrics
4. Generating logit/KLD/parity report

**Status:** Blocked on reference engine execution (requires T5500 access and reference engine setup)

## Evidence files

- `docs/formats/manifests/qwen4-ista-gsq-rco-iq3-xxs.json` (Q-01)
- `docs/formats/manifests/qwen4-ista-tensor-inventory.csv` (Q-02)
- `docs/research/2026-12-21-qwen4-deltanet-architecture.md` (Q-03)
- `docs/research/2026-12-21-qwen4-qsa-attention-architecture.md` (Q-04)
- `docs/research/2026-12-21-qwen4-moe-router-architecture.md` (Q-05)
- `docs/research/2026-12-21-qwen4-engram-ple-architecture.md` (Q-06)

## Existing baseline evidence

From P0.19f (2026-12-07):
- CPU baseline: 2.516 tok/s prefill, 1.992 tok/s decode (6 threads, CPUs 0-5)
- Base request smoke: 13 prompt tokens, 32 generated tokens, deterministic
- Adapter request smoke: Pi-Agent v2 LoRA registered and participated
- GPU1 smoke: 8 layers offloaded, 2.538 tok/s prompt, 2.365 tok/s decode
- Tool-call smoke: OpenAI-compatible /v1/chat/completions with tool_choice=required

These provide functional validation but not logit-level parity for Q-07.
