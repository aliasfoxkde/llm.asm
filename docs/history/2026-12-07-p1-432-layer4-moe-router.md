# P1.432 — Layer-4 MoE router

**Date:** 2026-12-07. **Result:** the F32 router projection and routing composition pass project, dense-reference and source checks.

The positioned capture binds `blk.4.ffn_gate_inp.weight` as F32 `[2304,128]` (1,179,648 bytes, SHA-256 `7d78f67e845fe4a55d5b6a74f2db93ea539c08709b72f9af2a669662473e5f9b`) to the normalized router input, logits, sigmoid probabilities, bias-adjusted selection scores, selected expert IDs and gathered weights. The router input matches P1.431 FFN RMSNorm output bitwise. All eight 128-row logits per token were run through the project F32 matvec and matched the captured logits within `9.537e-7` and independent dense F64 within `2.383e-7`; local and T5500 outputs are bitwise identical. Sigmoid error is `4.477e-8`. All 64 selected IDs equal top-eight ordering of the captured adjusted scores, and selected weights match the unbiased probability gather bitwise. All six callback pairs are 1/1.

Command: `make test-inkling-layer4-moe-router`. CPU0 on the T5500 Xeon X5675, one inference thread, CUDA hidden. The project runner is forced to the portable scalar F32 implementation and passes a no-AVX ISA audit. GPU0 retained 14,855 MiB at 0%; GPU1 was free. No expert matmul, generation, GPU, full-model runtime or performance result is claimed.

Evidence: [validation](evidence/2026-12-07-p1-432-validation.json), [capture](evidence/2026-12-07-p1-432-moe-router.tsv.gz), [T5500 state](evidence/2026-12-07-p1-432-t5500-state.txt), and [capture/runner/verifier](../../scripts/reference/inkling_layer4_moe_router_capture.cpp).

**Next:** P1.433 — validate selected layer-4 expert FFN composition.
