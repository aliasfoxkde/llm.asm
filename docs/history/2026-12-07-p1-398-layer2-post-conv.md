# P1.398 — Layer-2 attention post-convolution

The positioned T5500 CPU trace ties the `blk.2` Q5_K output projection to P1.397 bitwise, then records the causal four-tap convolution, zero initial history, reshape, residual and source `1/sqrt(5)` scaling. Window suffix, ordered F32 convolution and all 18,432 post-convolution/residual values validate exactly.

- [Validation](evidence/2026-12-07-p1-398-validation.json) and [compressed capture](evidence/2026-12-07-p1-398-post-conv.tsv.gz).
- Reproduce with `make test-inkling-layer2-post-conv`.
- Implementation: [capture](../../scripts/reference/inkling_layer2_post_conv_capture.cpp) and [validator](../../scripts/verify_inkling_layer2_post_conv.py).

Evidence covers visit 0/slot 0 and initial cache only. It does not establish recurrent cache updates, later layers, generation, GPU execution or performance.
