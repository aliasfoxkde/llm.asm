# P1.403 — Layer-2 FFN post-convolution and residual

The positioned T5500 CPU capture ties the MoE aggregate to P1.402 and the residual input to P1.399. The four-tap causal convolution starts with zero history; its window suffix and reshape match bitwise. Source-ordered F32 convolution has zero maximum error across 18,432 values. The source scale is `1/sqrt(5)` (`0.4472135901451111`); scaled output and final `l_out-2` residual are bitwise exact.

- [Validation](evidence/2026-12-07-p1-403-validation.json), [compressed capture](evidence/2026-12-07-p1-403-ffn-post-conv.tsv.gz), and [T5500/GPU state](evidence/2026-12-07-p1-403-t5500-state.txt).
- Reproduce with `make test-inkling-layer2-ffn-post-conv`.
- Implementation: [capture](../../scripts/reference/inkling_layer2_ffn_post_conv_capture.cpp) and [validator](../../scripts/verify_inkling_layer2_ffn_post_conv.py).

Evidence covers fixed prompt and initial cache only; no later-layer, full-generation, GPU or performance result is implied.
