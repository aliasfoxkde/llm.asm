# P7.1 Inkling IQ3_S Model Execution Contract

**Date:** 2026-12-13  
**Task:** P7.1 - Reconcile the selected model execution contract  
**Model:** Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf  
**Architecture:** `inkling2_loop` (GGUF v3)

## Artifact Identity

- **Repository:** ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF
- **Revision:** `f0da1097633dd7c2f5733e4077cff861be122245`
- **File:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`
- **Size:** 11,425,259,648 bytes
- **SHA-256:** `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`
- **Upstream runtime:** llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`

## GGUF Structure

- **Version:** 3
- **Alignment:** 32 bytes
- **Data offset:** 11,977,856 bytes
- **Tensor count:** 704

### Quantization Type Distribution

| Type ID | Type Name | Count |
|---------|-----------|-------|
| 0 | F32 | 478 |
| 8 | Q4_0 | 11 |
| 12 | Q5_0 | 22 |
| 13 | Q5_1 | 29 |
| 14 | Q8_0 | 49 |
| 16 | Q2_K | 6 |
| 17 | Q3_K | 2 |
| 18 | Q4_K | 6 |
| 19 | Q5_K | 3 |
| 20 | Q6_K | 21 |
| 21 | Q8_K | 4 |
| 22 | IQ2_XXS | 3 |
| 23 | IQ2_XS | 10 |
| 30 | IQ3_XXS | 57 |
| 42 | Q2_0 | 3 |

**Source:** [Tensor manifest](../history/evidence/2026-12-04-t5500-inkling-iq3s-tensor-manifest.json)

## Validated Operator Structure (P1 Layer-4)

P1 validated the following operators for layer-4 with fixed-prompt CPU capture:

### Attention Path
- **P1.422:** K/V short convolution (`blk.4.attn_{k,v}_conv.weight`, 4 taps, 1,024 channels)
- **P1.423:** K clipping and V RMSNorm
- **P1.424:** Relative logits
- **P1.425:** BF16 projections
- **P1.426:** Flash attention
- **P1.427:** Attention gate
- **P1.428:** Output projection
- **P1.429:** Post-convolution

### FFN Path
- **P1.430:** FFN input join
- **P1.431:** FFN mix
- **P1.432:** MoE router (`blk.4.ffn_gate_inp.weight`, F32 [2304,128])
- **P1.433:** Expert FFN composition
- **P1.434:** IQ4_NL expert down projections (`blk.4.ffn_down_exps.weight`, IQ4_NL [1152,2304,128,1])
- **P1.435:** IQ2_XXS gate/up expert projections

### Validated Tensor Roles (Layer-4)

| Tensor Name | Type | Shape | Role |
|-------------|------|-------|------|
| `blk.4.attn_k_conv.weight` | F32 | [1024,4] | K convolution |
| `blk.4.attn_v_conv.weight` | F32 | [1024,4] | V convolution |
| `blk.4.ffn_gate_inp.weight` | F32 | [2304,128] | MoE router |
| `blk.4.ffn_gate_up_exps.weight` | IQ2_XXS | [2304,2304,128,1] | Expert gate/up |
| `blk.4.ffn_down_exps.weight` | IQ4_NL | [1152,2304,128,1] | Expert down |

**Source:** P1.422-P1.435 reports in `docs/history/`

## Unresolved Assumptions

1. **Complete graph order:** P1 validated layer-4 operators in isolation. The full graph execution order across all layers is not yet documented.
2. **Loop topology:** The `inkling2_loop` architecture suggests recurrent structure, but the exact loop boundaries and state layout are not specified.
3. **Tokenizer/template:** Not yet validated or documented.
4. **State layout:** Recurrent state dimensions and update rules are not specified.
5. **Input/output shapes:** Token embedding and output projection shapes are not documented.

## Validation Boundary

- **Scope:** P1 validated fixed-prompt CPU capture for layer-4 operators only.
- **Limits:** No end-to-end runtime, token generation, model quality, GPU, or performance result is claimed.
- **Evidence:** Each P1 task has validation JSON, captured traces, and T5500 execution state in `docs/history/evidence/`.

## Next Steps

P7.2 will bind the validated artifact catalog to a runtime-owned model object, reusing existing catalog and verified range-reader work.

---

**Status:** Contract consolidated from P1 evidence. Unresolved assumptions documented for P7.2+ implementation.