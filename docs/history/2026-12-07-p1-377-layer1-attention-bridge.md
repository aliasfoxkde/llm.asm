# P1.377 — Layer-0 to layer-1 attention bridge

This task follows `l_out` from layer 0 through layer-1's depth mixer, RMSNorm and Q projection boundary. The pinned source audit covers `mix_stack`, query repeat, raw score matmul, scaled softmax, weighted-state matmul, SWA attention normalization and `wq` projection. The fixed prompt is `What is 1 + 1?`, with eight explicit positions at visit 0/slot 0.

The T5500 capture used the pinned CPU-only upstream build, CPU0 affinity, one inference and batch thread, `n_gpu_layers=0`, and empty `CUDA_VISIBLE_DEVICES`. The scalar validator confirms the layer-1 current state RMSNorm against layer-0 `l_out` (maximum absolute error `3.82e-6`), repeated single-query values bitwise, raw attention dot products (`5.73e-5` max error), scaled softmax probabilities (`5.97e-8`), and the weighted state mixer bitwise. The Q projection input agrees with independently reconstructed RMSNorm and channel weighting from the captured mixer output (maximum absolute error `9.54e-7`). The Q projection output shape is 3072×8 and finite; its quantized matrix multiply has no independent scalar oracle here.

- [Compressed trace](evidence/2026-12-07-p1-377-layer1-attention-bridge.tsv.gz); raw SHA-256 `6bfecd2c670c7f6f5039a0121ef6bda4cd460914a97e71140e31518e67e1fd07`.
- [Validation JSON](evidence/2026-12-07-p1-377-validation.json) and [T5500 state](evidence/2026-12-07-p1-377-t5500-state.json).
- Reproduction: `make test-inkling-layer1-attention-bridge` with the pinned upstream source and T5500 model path.
- Capture implementation: [C++ callback](../../scripts/reference/inkling_layer1_attention_bridge_capture.cpp); deterministic reference: [validator](../../scripts/verify_inkling_layer1_attention_bridge.py).

After the capture, GPU0 remained at 0% utilization with 14,855 MiB allocated; GPU1 remained at 0% with 0 MiB allocated. No GPU load was needed. This is a fixed-prompt graph-boundary validation, not a full runtime or performance result.
