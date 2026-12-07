# P1.401 — Layer-2 MoE router

The T5500 CPU capture ties the router input to P1.400's FFN norm output bitwise and records layer-2 logits, sigmoid probabilities, bias-adjusted selection scores, top-eight expert IDs, and selected unbiased weights for positions 0–7. All six callback request/observation pairs match. An independent sigmoid oracle has maximum error `6.42e-8`; for every position, all eight expert IDs match an independent descending sort of the captured selection scores and the selected weights match unbiased probability gathers bitwise.

- [Validation](evidence/2026-12-07-p1-401-validation.json), [compressed capture](evidence/2026-12-07-p1-401-moe-router.tsv.gz), and [T5500/GPU state](evidence/2026-12-07-p1-401-t5500-state.txt).
- Reproduce with `make test-inkling-layer2-moe-router`.
- Implementation: [capture](../../scripts/reference/inkling_layer2_moe_router_capture.cpp) and [validator](../../scripts/verify_inkling_layer2_moe_router.py).

The quantized router matrix projection has no independent matmul oracle. This closes the fixed-prompt routing boundary only; selected expert matrix operations, recurrent cache mutation, later layers, full generation, GPU execution and performance remain open.
