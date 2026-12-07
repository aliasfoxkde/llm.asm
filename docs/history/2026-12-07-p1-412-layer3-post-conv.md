# P1.412 — Layer-3 attention post-convolution

The T5500 capture ran the pinned Inkling CPU graph with `CUDA_VISIBLE_DEVICES=` and `taskset -c 0`. It captured 8 prompt positions and tied `blk.3.attn_output.weight` projection output to the P1.411 capture bitwise. Source-ordered four-tap F32 convolution, reshape, residual addition, and `1/sqrt(5)` scaling each matched with maximum absolute error 0 over 18,432 output values.

- [Machine-readable validation](evidence/2026-12-07-p1-412-validation.json)
- [Compressed graph capture](evidence/2026-12-07-p1-412-post-conv.tsv.gz)
- [T5500 execution and device state](evidence/2026-12-07-p1-412-t5500-state.txt)
- Reproduce with `make test-inkling-layer3-post-conv`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_post_conv_capture.cpp), [verifier](../../scripts/verify_inkling_layer3_post_conv.py).

The Python verifier parses the graph trace and computes a deterministic numerical oracle; it is not part of the inference runtime. This is a fixed-prompt, initial-cache CPU graph slice. It does not validate cache mutation, generation, full-model execution, GPU execution, or performance. At capture time GPU1 had 0 MiB allocated; GPU0 had 14,855 MiB allocated by another process. No GPU workload was run.
