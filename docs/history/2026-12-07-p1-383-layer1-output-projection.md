# P1.383 — Layer-1 attention output projection

The same-run positioned capture records the layer-1 flash/gate stages and `layer.wo` input/output. The projection input is bitwise identical to the P1.382 gated-attention output across all eight prompt positions. Pinned graph identity confirms `blk.1.attn_output.weight`, Q6_K (GGML type 14), GGUF shape `[3072,2304]`; its 5,806,080-byte payload hashes to `07af79f6dc41fe1df5f28e5963129fc93c9fc4a2305d7029af47c27cacd6b08f`.

The independent dense F64 reference decodes the captured Q6_K payload, packs each projection input row with the source-compatible Q8_K quantizer, and computes all 18,432 outputs. Maximum absolute error is `1.1672043e-7` (mean `9.9894885e-9`) against tolerance `0.005`. This validates the fixed-prompt projection boundary only. The following causal convolution, residual branch, full inference, optimized assembly integration, GPU execution and performance remain open.

- [Compressed capture](evidence/2026-12-07-p1-383-layer1-output-projection.tsv.gz); raw TSV SHA-256 `c4ae9e7c0054ef2d87a95d948e9d45861b62a8fd540d550f58970cc57c6e0aa2`.
- [Validation JSON](evidence/2026-12-07-p1-383-validation.json) and [T5500 state](evidence/2026-12-07-p1-383-t5500-state.json).
- Reproduce with `make test-inkling-layer1-output-projection`; the target rebuilds the strict-warning C++ capture, extracts the active weight from the loaded model, and checks the pinned payload identity.
- Capture implementation: [C++ graph callback](../../scripts/reference/inkling_layer1_output_projection_capture.cpp); independent reference: [Python validation harness](../../scripts/verify_inkling_layer1_output_projection.py).

The capture used CPU0, one inference and batch thread, `n_gpu_layers=0`, and an empty `CUDA_VISIBLE_DEVICES`. GPU1 remained at 0% utilization and 0 MiB allocated after the run; GPU0 remained at 0% with 14,855 MiB allocated by another process. This is correctness evidence, not a performance benchmark.
