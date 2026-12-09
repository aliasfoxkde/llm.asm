# P1.417 — Layer-3 FFN post-convolution and residual

The T5500 CPU trace ties the MoE input to P1.416 and the residual input to P1.413. Initial convolution history, the window suffix and reshape match exactly. Source-ordered four-tap F32 convolution has zero maximum error; the `1/sqrt(5)` scaled output and final `l_out-3` residual are bitwise exact across 18,432 values.

- [Machine-readable validation](evidence/2026-12-07-p1-417-validation.json)
- [Compressed graph capture](evidence/2026-12-07-p1-417-ffn-post-conv.tsv.gz)
- [T5500 device state](evidence/2026-12-07-p1-417-t5500-state.txt)
- Reproduce with `make test-inkling-layer3-ffn-post-conv`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_ffn_post_conv_capture.cpp), [verifier](../../scripts/verify_inkling_layer3_ffn_post_conv.py).

This is a fixed-prompt, initial-cache CPU graph slice. It does not validate cache mutation, generation, the full runtime, GPU execution or performance. Python performs only offline trace and arithmetic verification.
