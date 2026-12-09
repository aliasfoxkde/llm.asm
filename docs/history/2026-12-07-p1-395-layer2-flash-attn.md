# P1.395 — Layer-2 fused attention

The T5500 one-thread CPU graph capture records the layer-2 relative table, learned sink, table-minus-sink logits, Q/K/V operands, causal mask, relative-position indices, explicit sink and fused output. All 48 `FLASH_ATTN_EXT` callback requests were observed. The grouped-query head mapping, cache length 256, causal masking, relative lookup and sink path are checked by an independent dense F64 implementation.

Across all 24,576 attended values, maximum absolute error is `1.430511474609375e-6` (mean `2.3782723346243984e-8`) against the declared `5e-4` tolerance. Relative table/sink subtraction is exact and the explicit flash sink is zero. The upstream graph source and model artifact identities are pinned.

- [Validation JSON](evidence/2026-12-07-p1-395-validation.json) and [compressed same-run trace](evidence/2026-12-07-p1-395-flash-attn.tsv.gz).
- Reproduce with `make test-inkling-layer2-flash-attn`.
- Implementation: [C++ graph capture](../../scripts/reference/inkling_layer2_flash_attn_capture.cpp), [independent validator](../../scripts/verify_inkling_layer2_flash_attn.py), and shared [trace parser](../../scripts/verify_inkling_flash_attn.py).

This validates only the fixed prompt, visit 0 and initial state slot 0. Downstream attention gating, output projection, recurrent cache mutation, later layers, complete generation, GPU kernels and performance remain unvalidated.
