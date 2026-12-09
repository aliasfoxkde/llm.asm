# P1.399 — Layer-2 attention residual bridge

The same-run T5500 CPU trace ties `attn_out-2` to P1.398 bitwise and records the block input `l_out-1`. Source-ordered F32 residual addition matches `ffn_inp-2` bitwise for all 18,432 values. Both callbacks were requested and observed once, and the pinned source confirms the non-block-start residual branch (`attn_res_block_size=6`).

- [Validation](evidence/2026-12-07-p1-399-validation.json) and [compressed capture](evidence/2026-12-07-p1-399-ffn-input-join.tsv.gz).
- Reproduce with `make test-inkling-layer2-ffn-input-join`.
- Implementation: [capture](../../scripts/reference/inkling_layer2_ffn_input_join_capture.cpp) and [validator](../../scripts/verify_inkling_layer2_ffn_input_join.py).

This validates the fixed prompt and initial state only; it does not validate later FFN operations, cache mutation, generation, GPU execution or performance.
