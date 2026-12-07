# P1.415 — Layer-3 MoE router

The T5500 CPU graph capture ties its normalized router input to P1.414 `ffn_norm_scaled_output` bitwise and identifies `blk.3.ffn_gate_inp.weight` under the pinned model SHA. Across eight prompt positions, the sigmoid reference maximum error is `3.92e-8`; all top-eight expert IDs match independent sorting of bias-adjusted scores, and gathered unbiased route weights match bitwise. Six callback request/observation pairs match.

- [Machine-readable validation](evidence/2026-12-07-p1-415-validation.json)
- [Compressed graph capture](evidence/2026-12-07-p1-415-moe-router.tsv.gz)
- [T5500 device state](evidence/2026-12-07-p1-415-t5500-state.txt)
- Reproduce with `make test-inkling-layer3-moe-router`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_moe_router_capture.cpp), [verifier](../../scripts/verify_inkling_layer3_moe_router.py).

This validates router composition, not the quantized router matrix multiplication; that has no independent row oracle yet. Selected-expert FFNs, recurrent mutation, full generation, GPU execution and performance remain open. Python is used only for offline trace parsing and reference checks.
