# P1.366 — Layer-0 fused-attention arithmetic validation

Captured the raw layer-0 `FLASH_ATTN_EXT` query, key, value, mask, zero sink, relative indices and output together with the relative table, learned sink projection and table-minus-sink result. The capture serializes tensors from their evaluation callbacks so GGML's reused dynamic mask/index buffers are snapshotted while live. This was necessary: a first harness draft that read those source pointers after decode produced stale index data and was rejected.

The corrected capture explicitly assigns token positions 0–7. Its zero-position predecessor is preserved as [superseded evidence](evidence/2026-12-07-p1-366-layer0-flash-attn-zero-position-superseded.tsv.gz). The existing independent dense F64 oracle validates all 24,576 output values. Maximum absolute error is `1.9073486328125e-6` (mean `6.346947412083637e-9`) against the accepted `5e-4` limit. The independently recomputed F32 table-minus-learned-sink result matches the captured subtraction exactly. The explicit attention sink is exactly zero. Nonfinite mask sentinels are present for invalid positions; all other captured float tensors are finite, and all relative indices are within the table range.

- [Validation JSON](evidence/2026-12-07-p1-366-validation.json)
- [T5500 hardware/tool/model state](evidence/2026-12-07-p1-366-t5500-state.json)
- [Compressed raw same-run capture](evidence/2026-12-07-p1-366-layer0-flash-attn.tsv.gz)
- [Capture source](../../scripts/reference/inkling_layer0_flash_attn_capture.cpp)
- [Dense-reference validator](../../scripts/verify_inkling_layer0_flash_attn.py)
- [Existing shared dense oracle](../../scripts/verify_inkling_flash_attn.py)
- [Build/capture/validation Make targets](../../Makefile)

The pinned C++ tracer compiled on T5500 with GCC 13.3 using `-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`. It used CPU 0, one thread, `n_gpu_layers=0`, and an empty `CUDA_VISIBLE_DEVICES`. The post-run snapshot showed GPU1 idle at 0 MiB while GPU0 retained 14,855 MiB. No GPU work or performance benchmark was run.

**Boundary:** layer-0 fused attention and its table/sink subtraction match the pinned CPU reference. The captured activation comes from the fixed prompt and initial cache state. This does not establish full-sequence runtime correctness, stateful generation, optimized-kernel performance or complete Inkling support. **Next atomic work:** P1.367 — compose the validated layer-0 attention output with the learned gate and output projection/post-convolution path, capture each same-run boundary, and compare it against the independent C/reference operator chain before graph integration.
