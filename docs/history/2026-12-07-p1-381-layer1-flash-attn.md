# P1.381 — Layer-1 fused attention validation

The pinned CPU capture follows layer 1 through `FLASH_ATTN_EXT` for the fixed eight-token prompt at positions 0–7, visit 0/slot 0. It includes Q/K/V, the 256-position cache mask and relative-index tensor, the relative-bias table and learned sink, table-minus-sink logits, the explicit zero sink, and the fused-attention output. All 48 callback requests were observed; the captured flash node is `node_232`.

The independent dense F64 causal reference handles 24 query heads grouped over eight KV heads, applies the captured mask and indexed relative logits, and includes the explicit zero sink in softmax normalization. All 24,576 output values pass at absolute tolerance `5e-4`; maximum error is `1.9073486e-6` and mean error is `2.5150809e-8`. The relative table minus learned sink matches bitwise, and the explicit sink is zero. The capture is fixed-prompt CPU evidence only; it does not validate complete generation, cache writeback, GPU kernels, or performance.

- [Compressed raw capture](evidence/2026-12-07-p1-381-layer1-flash-attn.tsv.gz); raw TSV SHA-256 `fd6cfbae3e753cc2ac263cdcc95d53f15245648338d9eaface06100a9cc835ba`.
- [Validation JSON](evidence/2026-12-07-p1-381-validation.json) and [T5500 state](evidence/2026-12-07-p1-381-t5500-state.json).
- Reproduce with `make test-inkling-layer1-flash-attn`; strict C++ warning flags are used on the T5500 capture build.
- Capture implementation: [C++ graph callback](../../scripts/reference/inkling_layer1_flash_attn_capture.cpp); dense F64 validator: [Python reference harness](../../scripts/verify_inkling_layer1_flash_attn.py).

The task uses CPU0, one inference thread, one batch thread, `n_gpu_layers=0`, and an empty `CUDA_VISIBLE_DEVICES`. Post-capture, GPU1 was idle at 0% utilization and 0 MiB allocated. GPU0 was at 0% with 14,855 MiB allocated by another process. No GPU workload was launched.
