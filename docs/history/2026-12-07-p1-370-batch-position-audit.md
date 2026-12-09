# P1.370 — Extended-batch position audit

The P1.365–P1.369 captures all appended the eight prompt tokens with `llama_batch_ext_add_token` but did not call `llama_batch_ext_set_pos`. At the pinned llama.cpp revision, `llama_batch_ext::token::pos` is zero-initialized, and `add_token` documents that the position remains undefined until `set_token_pos` is called. Those captures therefore evaluated every prompt token at position 0.

The P1.177 recorder instead called `llama_batch_get_one`. The pinned compatibility converter assigns sequential positions when its legacy batch has no `pos` array. Rebuilding and replaying the P1.177 recorder on T5500 reproduced its layer-0 Q6_K projection input with maximum absolute error `3.814697e-6` and its output with `6.705523e-7`. The P1.368 zero-position capture differs from P1.177 input by `0.623827`; the corrected explicitly positioned P1.368 capture differs by only `3.814697e-6`.

- [Machine-readable audit](evidence/2026-12-07-p1-370-validation.json)
- [Replayed P1.177 Q6_K trace](evidence/2026-12-07-p1-370-replay-q6.tsv)
- [Preserved zero-position P1.368 trace](evidence/2026-12-07-p1-368-layer0-output-projection-zero-position-superseded.tsv.gz)
- [Corrected explicit-position P1.368 trace](evidence/2026-12-07-p1-368-layer0-output-projection.tsv.gz)
- [Reproducible verifier](../../scripts/verify_inkling_layer0_batch_positions.py)

This confirms a harness setup bug, not a Q6_K kernel discrepancy. P1.365–P1.369 raw zero-position artifacts remain preserved under `*-zero-position-superseded*`; the canonical evidence files now contain corrected captures with `position_ids=0,1,2,3,4,5,6,7`. The pinned source semantics were inspected in `src/llama-batch.cpp` and `src/llama-batch.h` at revision `171527522610996f5f0acf12334e185156ca8f44`.

**Next atomic work:** P1.371 — rerun and validate the complete layer-0 attention→gate→projection→post-convolution chain with explicit sequential positions.
