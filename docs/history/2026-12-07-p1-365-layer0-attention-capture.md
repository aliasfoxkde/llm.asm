# P1.365 — Layer-0 attention join capture

The pinned CPU callback tracer now records the physical layer-0 relative-bias table and padded weight, `Rcur`, learned sink projection and reshape, table-minus-sink result, zero sink, indexed `FLASH_ATTN_EXT` bindings, gate projection/sigmoid/product, output projection and final post-convolution `attn_out` node. It also records `Qcur`, `Kcur` and `Vcur` callbacks from the same fixed-prompt decode.

The corrected capture explicitly assigns sequential token positions 0–7; the prior trace with every position implicitly zero is preserved as [superseded evidence](evidence/2026-12-07-p1-365-layer0-capture-zero-position-superseded.tsv). The deterministic validator passes 21 graph roles, all expected tensor types/shapes and source edges, 48 fused-attention callback observations, the exact model and source hashes, and finite-value coverage for the selected tensors. The zero-sink values are all exactly zero. The one-thread CPU run used the fixed eight-token prompt `What is 1 + 1?` on T5500 CPU 0. The capture is structural and finite-value evidence; it does not validate attention arithmetic or runtime behavior.

- [Capture validation](evidence/2026-12-07-p1-365-validation.json)
- [T5500 hardware/tool/model state](evidence/2026-12-07-p1-365-t5500-state.json)
- [Captured graph and finite-value trace](evidence/2026-12-07-p1-365-layer0-capture.tsv)
- [Capture source](../../scripts/reference/inkling_layer0_attention_capture.cpp)
- [Deterministic validator](../../scripts/verify_inkling_layer0_attention_capture.py)
- [Build/capture/validation targets](../../Makefile)

The tracer was compiled on T5500 with GCC 13.3 using `-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`. `n_gpu_layers=0` and `CUDA_VISIBLE_DEVICES` was empty. The post-run snapshot showed GPU1 at 0% utilization and 0 MiB used; GPU0 retained 14,855 MiB in use. No GPU work or benchmark was run.

**Boundary:** one model-backed CPU attention-join capture with source, shape, callback-coverage and finiteness validation. The layer-0 attention arithmetic, gated output parity, full model runtime and performance remain unvalidated. **Next atomic work:** P1.366 — capture the raw layer-0 `FLASH_ATTN_EXT` operands and output, then run the existing independent dense F64 reference against the same-run output before implementing an optimized attention kernel.
