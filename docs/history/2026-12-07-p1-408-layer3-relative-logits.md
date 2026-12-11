# P1.408 — Layer-3 relative-logit inputs

The same-run trace ties the shared Q/R/sink projection input to P1.404's layer-3 Q path and captures layer-3 Q/R transforms, clipping weights, relative-bias table and learned sink. Q clipping max error is `1.91e-6`; R clipping max error is `4.77e-7`; the 196,800 relative-table dot values and table-minus-sink subtraction match exactly.

- [Validation](evidence/2026-12-07-p1-408-validation.json), [compressed capture](evidence/2026-12-07-p1-408-relative-logits.tsv.gz), and [T5500/GPU state](evidence/2026-12-07-p1-408-t5500-state.txt).
- Reproduce with `make test-inkling-layer3-relative-logits`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_relative_logits_capture.cpp) and [validator](../../scripts/verify_inkling_layer3_relative_logits.py).

This validates relative-logit inputs only; fused attention, cache writes, generation, GPU execution and throughput remain open.
