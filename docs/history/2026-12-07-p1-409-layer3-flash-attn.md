# P1.409 — Layer-3 fused attention

The T5500 CPU capture records all 48 `FLASH_ATTN_EXT` callback observations and ties relative-bias input to P1.408's validated layer-3 table-minus-sink values. The independent dense F64 reference matches all 24,576 output elements with maximum error `9.54e-7` (limit `5e-4`); key cache length is 256 and the explicit zero sink matches exactly.

- [Validation](evidence/2026-12-07-p1-409-validation.json), [compressed capture](evidence/2026-12-07-p1-409-flash-attn.tsv.gz), and [T5500/GPU state](evidence/2026-12-07-p1-409-t5500-state.txt).
- Reproduce with `make test-inkling-layer3-flash-attn`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_flash_attn_capture.cpp) and [validator](../../scripts/verify_inkling_layer3_flash_attn.py).

This is fixed-prompt CPU attention validation; cache mutation, generation, GPU execution and performance remain open.
