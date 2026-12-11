# P1.413 — Layer-3 attention residual bridge into `ffn_inp`

The T5500 capture ran the pinned CPU graph with GPU visibility disabled and CPU0 affinity. Its `attn_out-3` matches the P1.412 post-convolution output bitwise. The residual input is `l_out-2`, the graph selects the non-block-start attention residual branch, and the source-ordered F32 addition matches `ffn_inp-3` bitwise across 18,432 values. The attention-output and FFN-input callbacks each have one request and observation; all 48 flash callbacks were observed.

- [Machine-readable validation](evidence/2026-12-07-p1-413-validation.json)
- [Compressed graph capture](evidence/2026-12-07-p1-413-ffn-input-join.tsv.gz)
- [T5500 device state](evidence/2026-12-07-p1-413-t5500-state.txt)
- Reproduce with `make test-inkling-layer3-ffn-input-join`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_ffn_input_join_capture.cpp), [verifier](../../scripts/verify_inkling_layer3_ffn_input_join.py).

Python is used only to parse the trace, tie it to P1.412, and calculate deterministic F32 references. It is not part of the inference runtime. This is one fixed-prompt, initial-state CPU graph slice; it does not validate later FFN work, state mutation, generation, GPU execution, or performance.
