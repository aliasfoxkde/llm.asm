# P1.410 — Layer-3 attention gate

The same-run capture matches the P1.409 flash output bitwise. Across 24,576 values, sigmoid matches an independent logistic reference within `5.96e-8` (limit `1e-7`) and the gated product is bitwise exact.

- [Validation](evidence/2026-12-07-p1-410-validation.json), [compressed capture](evidence/2026-12-07-p1-410-attn-gate.tsv.gz), and [T5500/GPU state](evidence/2026-12-07-p1-410-t5500-state.txt).
- Reproduce with `make test-inkling-layer3-attn-gate`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_attn_gate_capture.cpp) and [validator](../../scripts/verify_inkling_layer3_attn_gate.py).

Output projection, cache updates, generation, GPU execution and throughput remain separate validation work.
