# P1.379 — Layer-1 K clipping and V RMSNorm

This validation reuses the accepted same-run P1.378 capture and pins the Inkling2 graph source plus GGML CPU operator implementation. It reconstructs the static convolution residual `f32((projection + convolution) * f32(1/sqrt(5)))`, applies per-head K L2 clipping with the captured threshold, and applies per-head V RMSNorm with the captured epsilon.

The source-ordered CPU references check all 16,384 layer-1 K/V callback values. K L2 clipping matches with maximum absolute error `1.91e-6`; V RMSNorm matches exactly. The K threshold is `22.6274166`, and 23 of 64 token/head rows exceed it. The V RMSNorm epsilon is `1e-6`. This closes the post-convolution arithmetic boundary for the fixed prompt and initial cache; state/cache writeback and later attention operations remain open.

- [Validation JSON](evidence/2026-12-07-p1-379-validation.json), tied to the [P1.378 capture](evidence/2026-12-07-p1-378-layer1-kv-conv.tsv.gz) and its [validation](evidence/2026-12-07-p1-378-validation.json).
- [P1.378 T5500 state](evidence/2026-12-07-p1-378-t5500-state.json) records CPU/GPU state for the same-run capture; P1.379 itself is a local deterministic validation and adds no device load.
- Reproduction: `make test-inkling-layer1-kv-norm`.
- Deterministic reference: [validator](../../scripts/verify_inkling_layer1_kv_norm.py).

No full-model, cache-writeback or performance claim is made.
