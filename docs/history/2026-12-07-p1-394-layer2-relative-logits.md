# P1.394 — Layer-2 Q/R transforms and relative logits

The one-thread T5500 CPU capture records layer-2 Q/R projection outputs, learned clip weights, relative-bias matrix, table projection, sink projection and table-minus-sink values for the fixed eight-token prompt. Q/R outputs are selected by expected graph node plus `blk.2` source-weight ancestry to avoid conflating repeated layer callbacks.

Independent per-head L2 references validate Q to `3.814697265625e-6` and R to `9.5367431640625e-7`. The independent ordered-F32 relative-bias table computation checks all 196,800 values with zero error; sink subtraction is also exact. The capture is pinned to model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` and upstream revision `171527522610996f5f0acf12334e185156ca8f44`.

- [Validation JSON](evidence/2026-12-07-p1-394-validation.json), [T5500 state](evidence/2026-12-07-p1-394-t5500-state.txt), and [compressed same-run trace](evidence/2026-12-07-p1-394-relative-logits.tsv.gz).
- Reproduce with `make test-inkling-layer2-relative-logits`.
- Implementation: [C++ graph capture](../../scripts/reference/inkling_layer2_relative_logits_capture.cpp) and [Python independent validator](../../scripts/verify_inkling_layer2_relative_logits.py).

This covers the fixed prompt, visit 0 and state slot 0 only. It does not establish fused-attention, cache mutation, generation, GPU or performance support.
