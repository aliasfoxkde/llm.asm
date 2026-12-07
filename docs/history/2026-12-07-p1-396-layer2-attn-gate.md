# P1.396 — Layer-2 attention gate

The one-thread T5500 CPU capture records the layer-2 fused-attention callback, `blk.2` gate projection input/output, sigmoid and gated product. The flash tensor matches the archived P1.395 output bitwise. All 48 flash callback requests and observations match.

The independent F64 logistic reference validates 24,576 sigmoid values with maximum absolute error `5.960464477539063e-8` (limit `1e-7`). Multiplication of flash output by captured sigmoid output matches the gated tensor bitwise. The quantized gate matrix projection still has no independent row oracle.

- [Validation JSON](evidence/2026-12-07-p1-396-validation.json) and [compressed same-run trace](evidence/2026-12-07-p1-396-attn-gate.tsv.gz).
- Reproduce with `make test-inkling-layer2-attn-gate`.
- Implementation: [C++ graph capture](../../scripts/reference/inkling_layer2_attn_gate_capture.cpp) and [independent validator](../../scripts/verify_inkling_layer2_attn_gate.py).

The result covers only the fixed prompt, visit 0 and slot 0. It does not establish output projection, recurrent cache mutation, later-layer execution, generation, GPU execution or performance.
