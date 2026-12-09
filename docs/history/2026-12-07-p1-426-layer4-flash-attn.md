# P1.426 — Layer-4 fused attention

**Date:** 2026-12-07. **Result:** captured CPU fused attention matches an independent dense F64 reference.

## Graph and operands

The pinned CPU graph capture records all 48 `FLASH_ATTN_EXT` callbacks and the selected layer-4 node for the fixed eight-token prompt at positions 0–7, visit 0/state slot 0. The relative-logit operand matches the P1.424 table-minus-sink capture; Q matches the validated Q transform after the graph's head/token transpose. K/V cache entries match the P1.422 normalized outputs after exact F16 cache conversion (zero error); 248 unused initial cache positions per head are zero. The explicit attention sink is zero, and relative-table/sink subtraction is exact.

## Dense reference results

- Key cache length: 256.
- Attention outputs checked: 24,576.
- Independent dense F64 maximum absolute error: `9.5367431640625e-7` (limit `5e-4`).
- Mean absolute error: `2.115064567931313e-8`.
- Flash precision mode: 10; scale: `1/sqrt(128)`; ALiBi and softcap are zero.
- Command: `make test-inkling-layer4-flash-attn`. The gzip archive revalidates to the same JSON.

## Limits

This is a fixed-prompt, initial-cache CPU graph slice. It does not validate cache writeback, later visits, generation, complete model execution, GPU execution or performance. The project still lacks an end-to-end Inkling runtime.

Evidence: [validation](evidence/2026-12-07-p1-426-validation.json), [capture](evidence/2026-12-07-p1-426-flash-attn.tsv.gz), [T5500 state](evidence/2026-12-07-p1-426-t5500-state.txt), [capture implementation](../../scripts/reference/inkling_layer4_flash_attn_capture.cpp), and [verifier](../../scripts/verify_inkling_layer4_flash_attn.py).

**Next:** P1.427 — validate the layer-4 attention gate and gated output.
