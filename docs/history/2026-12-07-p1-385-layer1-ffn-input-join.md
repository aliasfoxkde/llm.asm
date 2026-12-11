# P1.385 — Layer-1 attention residual bridge into `ffn_inp`

The same-run positioned capture records layer-1 `attn_out-1`, its exact block input `l_out-0`, the residual-add output `ffn_inp-1`, and callback request/observation counts. Pinned source shows the non-block-start branch adds `inpSA` and attention output, then assigns and reports `ffn_inp`. Both `attn_out` and `ffn_inp` callbacks were requested and observed once. The captured `attn_out` matches P1.384 bitwise.

An initial verifier attempt read the block input through the residual node's source pointer after computation and found the buffer had been reused by the scheduler; the observed source then aliased the residual result. The final capture records `l_out-0` at its own evaluation callback, then proves the residual add's source pointer is that same tensor. With the live input preserved, the source-ordered F32 addition reproduces all 18,432 `ffn_inp` values bitwise (maximum absolute error `0.0`).

- [Compressed capture](evidence/2026-12-07-p1-385-layer1-ffn-input-join.tsv.gz); raw TSV SHA-256 `aeeb0635bf25f68e2049b0792ff70013b3bace6d1b066f4303dc4d1c46898918`.
- [Validation JSON](evidence/2026-12-07-p1-385-validation.json) and [T5500 state](evidence/2026-12-07-p1-385-t5500-state.json).
- Reproduce with `make test-inkling-layer1-ffn-input-join`.
- Capture implementation: [C++ graph callback](../../scripts/reference/inkling_layer1_ffn_input_join_capture.cpp); scalar/source validator: [Python harness](../../scripts/verify_inkling_layer1_ffn_input_join.py).

This is fixed-prompt CPU evidence at visit 0/slot 0, using CPU0 and one inference/batch thread with GPU layers disabled. Post-run GPU1 was 0% utilized with 0 MiB allocated; GPU0 was 0% utilized with 14,855 MiB allocated by another process. No full-model or performance claim is made. The layer-1 FFN state mixer and normalization remain open for P1.386.
