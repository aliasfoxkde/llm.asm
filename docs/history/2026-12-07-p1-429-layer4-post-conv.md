# P1.429 — Layer-4 attention post-convolution and residual

**Date:** 2026-12-07. **Result:** the layer-4 four-tap convolution, residual and attention-output scaling match the pinned CPU graph bitwise.

The positioned same-run capture ties `blk.4.attn_output.weight` projection output to P1.428. It captures the 11-value causal window for each of 2,304 channels, the active `blk.4.attn_post_conv.weight` `[4,2304]`, raw convolution output, reshaped output, residual sum and `attn_out-4`. On the initial visit the first three history values are zero and each window suffix matches the projection output bitwise.

The source-ordered F32 four-tap convolution, reshape, residual addition and `1/sqrt(5)` scaling each match across 18,432 values with maximum absolute error 0. Graph source and pinned GGML CPU-op source hashes are checked.

Command: `make test-inkling-layer4-post-conv`. Capture ran on the T5500 Xeon X5675 with CPU0 affinity, one inference thread and CUDA hidden. GPU0 retained 14,855 MiB at 0%; GPU1 was free at 0 MiB. No GPU compute or performance benchmark was run.

This validates only the fixed eight-token prompt and initial cache state. Cache writeback, subsequent visits, generation, complete model runtime, GPU execution and performance are not established.

Evidence: [validation](evidence/2026-12-07-p1-429-validation.json), [capture](evidence/2026-12-07-p1-429-post-conv.tsv.gz), [T5500 state](evidence/2026-12-07-p1-429-t5500-state.txt), and [capture/verifier](../../scripts/reference/inkling_layer4_post_conv_capture.cpp).

**Next:** P1.430 — validate the layer-4 attention residual join into `ffn_inp`.
