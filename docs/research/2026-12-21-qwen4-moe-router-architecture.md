# Q-05: MoE router/top-k/shared expert behavior

**Completed:** 2026-12-21
**Task:** Q-05 from Phase Q (Qwen4 and Engram)
**Prerequisite:** Q-02 (complete)

## Objective

Map the Mixture-of-Experts (MoE) router, top-k selection, and shared expert behavior for Qwen4-35B-A3B.

## Architecture overview

Qwen4 uses a **Mixture-of-Experts** architecture with:
- **256 routed experts** per layer
- **Top-8 selection**: 8 experts selected per token
- **1 shared expert** per layer (always active)
- **40 layers** total

## MoE configuration

From GGUF metadata:
- **expert_count**: 256 (total routed experts per layer)
- **expert_used_count**: 8 (top-k experts selected per token)
- **expert_feed_forward_length**: 512 (intermediate dimension for routed experts)
- **expert_shared_feed_forward_length**: 512 (intermediate dimension for shared expert)

## MoE tensor inventory

From Q-02 tensor inventory, each layer contains:

**Router/gating:**
- `blk.{i}.ffn_gate_inp.weight`: shape [2048, 256], type F32 (router projection to 256 experts)
- `blk.{i}.ffn_gate_inp_shexp.weight`: shape [2048], type F32 (shared expert gate)

**Routed experts (256 per layer):**
- `blk.{i}.ffn_gate_exps.weight`: shape [2048, 512, 256], type varies (gate projection for all experts)
- `blk.{i}.ffn_up_exps.weight`: shape [2048, 512, 256], type varies (up projection for all experts)
- `blk.{i}.ffn_down_exps.weight`: shape [512, 2048, 256], type varies (down projection for all experts)

**Shared expert (1 per layer):**
- `blk.{i}.ffn_gate_shexp.weight`: shape [2048, 512], type Q5_0 (shared expert gate)
- `blk.{i}.ffn_up_shexp.weight`: shape [2048, 512], type Q5_0 (shared expert up)
- `blk.{i}.ffn_down_shexp.weight`: shape [512, 2048], type Q5_0 (shared expert down)

## Quantization patterns

Routed experts use various quantization types across layers:
- **IQ4_NL** (type 21): blk.0 down projection
- **Q6_K** (type 16): blk.0 gate/up, blk.1 down, blk.2 gate/up
- **IQ4_XS** (type 29): blk.1 gate/up
- **IQ2_XXS** (type 17): blk.2 down
- **IQ3_S** (type 22): blk.3 all projections

Shared experts consistently use **Q5_0** (type 8).

## MoE forward path (inferred from tensor shapes)

```
Input: hidden_state [batch, seq_len, 2048]

1. Router projection:
   router_logits = linear_gate_inp(hidden_state) -> [batch, seq_len, 256]

2. Top-k selection:
   top_k_indices = topk(router_logits, k=8) -> [batch, seq_len, 8]
   top_k_weights = softmax(gather(router_logits, top_k_indices))

3. Shared expert (always active):
   shared_gate = linear_gate_shexp(hidden_state) -> [batch, seq_len, 512]
   shared_up = linear_up_shexp(hidden_state) -> [batch, seq_len, 512]
   shared_down = linear_down_shexp(gelu(shared_gate) * shared_up) -> [batch, seq_len, 2048]

4. Routed experts (top-8 selected):
   For each selected expert e in top_k_indices:
     gate_e = gather(ffn_gate_exps, e) @ hidden_state -> [batch, seq_len, 512]
     up_e = gather(ffn_up_exps, e) @ hidden_state -> [batch, seq_len, 512]
     down_e = gather(ffn_down_exps, e) @ (gelu(gate_e) * up_e) -> [batch, seq_len, 2048]

   expert_output = sum(top_k_weights[e] * down_e for e in top_k_indices)

5. Combine shared + routed:
   output = shared_down + expert_output

Output: hidden_state [batch, seq_len, 2048]
```

## Expert activation pattern

- **Router**: Projects hidden state to 256 expert scores
- **Top-k**: Selects 8 highest-scoring experts per token
- **Shared expert**: Always active, provides baseline capacity
- **Routed experts**: Only selected experts compute, enabling sparse activation

## Memory efficiency

- **Total expert weights**: 256 experts × 3 projections × 2048 × 512 = ~805M parameters per layer
- **Active parameters**: 8 routed + 1 shared = 9 experts per token
- **Sparsity**: 8/256 = 3.125% of routed experts active per token

## Integration with hyperconnections

MoE output feeds into the hyperconnection system:
- `blk.{i}.hc_ffn_*`: FFN stream hyperconnections
- Four residual streams with learned gates

## Limitations

- **Exact router implementation**: Inferred from tensor shapes; exact scoring/softmax mechanism not documented
- **Expert loading**: How experts are loaded/evicted not documented
- **Reference outputs**: Not captured; requires running reference engine (Q-07)
- **Expert specialization**: How experts specialize not documented

## Evidence

- Tensor inventory: `docs/formats/manifests/qwen4-ista-tensor-inventory.csv`
- GGUF metadata: MoE config extracted from Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
- Research docs: `docs/research/2026-12-05-qwen4-model-target.md`

## Next task

Q-06: Map Engram hash/index, projections, gates and lookup semantics
