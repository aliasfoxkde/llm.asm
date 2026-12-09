# P1.380 — Layer-1 Q/R transforms and relative-logit input

The positioned CPU capture follows the shared layer-1 SWA input through Q and relative-position projections, learned per-head Q/R clip weights, the relative-bias table, sink projection, and table-minus-sink result. It records the fixed eight-token prompt at positions 0–7, visit 0/slot 0. Pinned source confirms Q/R/sink projections share the normalized input and identifies the `SCALE(L2_NORM(...))` clipping stages.

The independent scalar validator checks Q and R projection inputs are bitwise equal to the sink input; Q clip error is `9.54e-7` and R clip error is `9.54e-7`. It recomputes all 196,800 relative table values from the captured F32 bias and clipped R tensor with zero maximum error, including the padded row. The learned sink subtraction is bitwise exact. Quantized Q/R/sink projection products have no independent matrix oracle in this task. The capture ends at the relative-logit input to fused attention.

- [Compressed capture](evidence/2026-12-07-p1-380-layer1-relative-logits.tsv.gz); raw SHA-256 `533c5d005a38498345bdbe5851337ac2c1c0835b414e03eeac9228a4e3c3803a`.
- [Validation JSON](evidence/2026-12-07-p1-380-validation.json) and [T5500 state](evidence/2026-12-07-p1-380-t5500-state.json).
- Reproduction: `make test-inkling-layer1-relative-logits` with the pinned upstream source and model.
- Capture implementation: [C++ callback](../../scripts/reference/inkling_layer1_relative_logits_capture.cpp); deterministic reference: [validator](../../scripts/verify_inkling_layer1_relative_logits.py).

After capture, GPU0 remained at 0% utilization with 14,855 MiB allocated; GPU1 remained at 0% with 0 MiB allocated. No fused-attention, full-runtime or performance claim is made.
