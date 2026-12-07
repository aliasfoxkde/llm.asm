# P1.389 — Layer-1 FFN post-convolution and residual

The T5500 CPU capture records layer-1 MoE output, the FFN residual input, initial-state convolution window and weights, raw convolution output and reshape, scaled `ffn_out`, and final `l_out`. The MoE output matches P1.388 bitwise; the residual input matches the P1.385 `ffn_inp` bridge bitwise. The pinned graph records four taps and 2,304 channels.

At visit 0/slot 0, all three history taps per channel are zero, and each window suffix equals the MoE output. Source-ordered four-tap F32 convolution and reshape are exact; `ffn_out` follows the pinned `1/sqrt(5)` scaling and residual addition matches all 18,432 outputs bitwise.

- [Compressed capture](evidence/2026-12-07-p1-389-layer1-ffn-post-conv.tsv.gz).
- [Validation JSON](evidence/2026-12-07-p1-389-validation.json) and [T5500 post-run state](evidence/2026-12-07-p1-389-t5500-state.txt).
- Reproduce with `make test-inkling-layer1-ffn-post-conv`; validation cross-checks P1.388 MoE output and P1.385 FFN residual input.
- Capture implementation: [C++ graph callback](../../scripts/reference/inkling_layer1_ffn_post_conv_capture.cpp); arithmetic oracle: [Python validator](../../scripts/verify_inkling_layer1_ffn_post_conv.py).

The run used CPU0, one inference and batch thread, GPU layers disabled and an empty CUDA visibility mask. GPU1 remained idle; GPU0 had 14,855 MiB allocated by another process. This is fixed-prompt initial-state CPU graph evidence, not a full-generation or performance result.
