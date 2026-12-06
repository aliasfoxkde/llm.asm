# P1.243 — Merged gate/up projection kernel coverage audit

## Findings

The pinned model inventory identifies layer-11 `blk.11.ffn_gate_up_exps.weight` as GGML type 18 (`IQ3_XXS`), shape `[2304,2304,128]`, 260,112,384 payload bytes. The upstream Inkling graph passes this tensor to indexed `MUL_MAT_ID`; its CPU type traits pair IQ3_XXS with Q8_K, and the tiled `MUL_MAT_ID` dispatch contains a dedicated IQ3_XXS path. Existing project artifacts include a standalone Python IQ3_XXS decoder and generic GGUF reader, plus the in-tree Q8_K activation quantizer. They do not include an IQ3_XXS×Q8_K row-dot, route-dispatch, or indexed projection kernel. Existing in-tree quantized row kernels cover Q4_K, Q5_K, Q6_K and IQ4_NL.

P1.240 captures the model-backed gate/up projection outputs, but not the exact matrix input; P1.227 captures the normalized FFN activation sent to the router. The source's `build_lora_mm_id` applies a possible Hadamard input transform before `MUL_MAT_ID`, so the next capture must prove the layer-11 gate/up activation input and transform behavior before feeding it into a new low-bit row operator. P1.170 already provides a source-validated Q8_K quantizer.

## Next atomic task

P1.244 captures the immediate layer-11 `ffn_moe_gate_up` matrix input and proves whether it is identical to P1.227's normalized router activation at slots 11/29/41. It also records any model-specific Hadamard transform ancestry and checks tensor shape, token order and expert IDs. Only after that bridge should P1.245 define and validate a baseline-safe IQ3_XXS×Q8_K row-dot ABI.

## Evidence and limits

- [Pinned source and model inventory record](evidence/2026-12-06-p1-243-source.txt)
- [P1.240 gate/up capture](evidence/2026-12-06-p1-240-situ.tsv.gz) and [P1.242 bridge result](evidence/2026-12-06-p1-242-validation.json)
- [P1.170 Q8_K quantizer evidence](evidence/2026-12-05-p1-170-q8-k-quantizer.json)
- In-tree kernel inventory: `shared/iq4_nl_matmul.asm`, `shared/q4_k_matmul.asm`, `shared/q5_k_matmul.asm`, `shared/q6_k_matmul.asm`.

This is a source and coverage audit. It adds no IQ3_XXS arithmetic, runtime support, generation, quality/performance, GPU or hybrid claim.
