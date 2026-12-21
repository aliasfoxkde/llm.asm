# Q-03: Gated DeltaNet state and reference forward path

**Completed:** 2026-12-21
**Task:** Q-03 from Phase Q (Qwen4 and Engram)
**Prerequisite:** Q-02 (complete)

## Objective

Map the Gated DeltaNet (GDN) state and reference forward path for Qwen4-35B-A3B.

## Architecture overview

Qwen4 uses a **40-layer hybrid architecture** with alternating Gated DeltaNet and Qwen Sparse Attention (QSA) layers:
- **Pattern**: 3 GDN layers followed by 1 QSA layer (repeated)
- **Total**: 30 GDN layers, 10 QSA layers
- **Full attention interval**: Every 4th layer uses full attention (QSA)

## Gated DeltaNet configuration

From GGUF metadata:
- **conv_kernel**: 4 (depthwise convolution kernel size)
- **state_size**: 32 (recurrent state dimension)
- **group_count**: 4 (number of groups in grouped convolution)
- **time_step_rank**: 8 (rank for time step projection)
- **inner_size**: 32 (inner dimension for SSM operations)

## GDN tensor inventory

From Q-02 tensor inventory, each GDN layer contains:
- `blk.{i}.ssm_a`: shape [32], type F32 (state decay parameter)
- `blk.{i}.ssm_beta_alpha.weight`: shape [2048, 64], type F16 (beta/alpha projection)
- `blk.{i}.ssm_conv1d.weight`: shape [4, 8192], type F32 (depthwise convolution)
- `blk.{i}.ssm_dt.bias`: shape [32], type F32 (time step bias)
- `blk.{i}.ssm_norm.weight`: shape [128], type F32 (normalization)
- `blk.{i}.ssm_out.weight`: shape [4096, 2048], type Q4_K (output projection)

## GDN forward path (inferred from tensor shapes)

1. **Input projection**: Project hidden state to SSM inner dimension
2. **Convolution**: Apply depthwise 1D convolution (kernel=4, groups=4)
3. **State update**: Update recurrent state (size=32) using:
   - Decay parameter `a` (per state dimension)
   - Beta/alpha gating from projection
   - Time step modulation
4. **Normalization**: Apply RMS normalization (dim=128)
5. **Output projection**: Project to hidden dimension (2048)

## State semantics

- **Recurrent state**: Fixed-size state (32 dimensions per group) maintained across tokens
- **No KV cache**: Unlike attention, GDN maintains a compact running state
- **State isolation**: Each repeated loop pass needs correctly isolated state (from research docs)

## Reference forward path

Based on tensor shapes and research documentation:

```
Input: hidden_state [batch, seq_len, 2048]

1. Project to SSM space:
   ssm_input = linear(hidden_state) -> [batch, seq_len, 32*4]

2. Depthwise convolution:
   conv_out = conv1d(ssm_input, kernel=4, groups=4) -> [batch, seq_len, 32*4]

3. Recurrent state update:
   For each time step t:
     state[t] = decay * state[t-1] + beta_alpha_gate * conv_out[t]

4. Normalization:
   norm_out = rms_norm(state, dim=128)

5. Output projection:
   output = linear(norm_out) -> [batch, seq_len, 2048]

Output: hidden_state [batch, seq_len, 2048]
```

## Integration with hyperconnections

Qwen4 uses **four residual streams** with learned gates (hyperconnections):
- `blk.{i}.hc_attn_*`: attention stream hyperconnections
- `blk.{i}.hc_ffn_*`: FFN stream hyperconnections
- GDN output feeds into the hyperconnection system

## Limitations

- **Exact forward path**: Inferred from tensor shapes and research docs; exact implementation requires reference engine
- **State initialization**: Initial state values not documented
- **Gate computation**: Exact beta/alpha gating mechanism not fully specified
- **Reference traces**: Not captured; requires running reference engine (Q-07)

## Evidence

- Tensor inventory: `docs/formats/manifests/qwen4-ista-tensor-inventory.csv`
- GGUF metadata: SSM config extracted from Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
- Research docs: `docs/research/2026-12-05-qwen4-model-target.md`, `docs/research/2026-12-qwen4-rco-quantization-and-loop-adapter-review.md`

## Next task

Q-04: Map QSA/indexer and attention path
