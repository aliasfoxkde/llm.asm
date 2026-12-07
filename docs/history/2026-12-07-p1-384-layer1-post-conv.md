# P1.384 — Layer-1 post-projection convolution and `attn_out`

The positioned same-run capture records the projection output, causal history/window, four-tap `blk.1.attn_post_conv.weight`, raw `SSM_CONV` result, reshaped convolution, residual addition, and scaled `attn_out`. The pinned source contract is projection `node_238` → convolution `node_245` → residual `node_247` → `attn_out-1`; all 48 fused-attention callbacks are observed. At visit 0/slot 0, the three initial history positions are zero and the current eight-token window suffix equals projection output bitwise.

An ordered scalar F32 four-tap reference matches convolution, reshape, residual addition, and source scale across all 18,432 values exactly (maximum error `0.0`, tolerance `2e-6`). The captured scale is `0x1.c9f25cp-2`, the pinned F32 `1/sqrt(5)` factor for four convolution taps plus residual. Graph and CPU operator sources are checked by SHA-256 against the pinned llama.cpp revision.

- [Compressed capture](evidence/2026-12-07-p1-384-layer1-post-conv.tsv.gz); raw TSV SHA-256 `d268e8d8647267026f6527ca432d2d53f0d66158efa9a96ab77897d8f5fbbd42`.
- [Validation JSON](evidence/2026-12-07-p1-384-validation.json) and [T5500 state](evidence/2026-12-07-p1-384-t5500-state.json).
- Reproduce with `make test-inkling-layer1-post-conv`; strict C++ warnings are errors and the validator checks the pinned graph and CPU source hashes.
- Capture implementation: [C++ callback](../../scripts/reference/inkling_layer1_post_conv_capture.cpp); independent reference: [Python validator](../../scripts/verify_inkling_layer1_post_conv.py).

The capture used CPU0, one inference and batch thread, `n_gpu_layers=0`, and an empty `CUDA_VISIBLE_DEVICES`. GPU1 remained at 0% utilization and 0 MiB allocated; GPU0 remained at 0% with 14,855 MiB allocated by another process. No performance benchmark or GPU workload was run. Layer-1 residual joining into the FFN input remains for P1.385.
