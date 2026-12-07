# P1.382 — Layer-1 gated-attention validation

The positioned capture records layer-1 fused attention, the Q5 gate projection input and output, sigmoid output, and gated attention product from one pinned CPU decode. It confirms graph identities `node_232` (flash), `node_231` (table-minus-sink source), `node_235` (gate projection), `node_236` (sigmoid), and `node_237` (gated product), and observes all 48 flash callback requests. Its flash output matches the independently validated P1.381 layer-1 capture bitwise.

All 24,576 sigmoid values match an independent F64 logistic calculation rounded to F32 with maximum absolute error `5.9604645e-8` (tolerance `1e-7`). The elementwise product of the same-run flash output and captured sigmoid reproduces the gated attention output bitwise. The Q5 gate projection itself has no independent matrix oracle in this task, and later output projection, post-convolution, complete inference and performance are not claimed.

- [Compressed capture](evidence/2026-12-07-p1-382-layer1-attn-gate.tsv.gz); raw TSV SHA-256 `58b8961c2548e49b1cfe44814a38dc72c4661009dbca132c374b487d1fdb50d1`.
- [Validation JSON](evidence/2026-12-07-p1-382-validation.json) and [T5500 state](evidence/2026-12-07-p1-382-t5500-state.json).
- Reproduce with `make test-inkling-layer1-attn-gate`; the T5500 capture uses strict GCC warning flags.
- Capture implementation: [C++ callback](../../scripts/reference/inkling_layer1_attn_gate_capture.cpp); scalar validator: [Python reference harness](../../scripts/verify_inkling_layer1_attn_gate.py).

The capture used CPU0, one inference thread, one batch thread, `n_gpu_layers=0`, and an empty `CUDA_VISIBLE_DEVICES`. GPU1 remained at 0% utilization and 0 MiB allocated after the run; GPU0 remained at 0% with 14,855 MiB allocated by another process. No GPU workload or performance benchmark was run.
