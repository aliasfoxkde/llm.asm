# P1.387 — Layer-1 MoE router

The pinned T5500 CPU capture follows the layer-1 FFN RMSNorm and learned-weight multiplication into the router, then records 128 router logits and sigmoid probabilities, bias-adjusted selection scores, top-eight expert IDs, and selected unbiased weights for positions 0–7. The router input matches the P1.386 `ffn_norm_scaled_output` bitwise. All six callback request/observation pairs match at 1/1.

The independent scalar sigmoid reference has maximum absolute error `4.52e-8`. For every position, all eight selected IDs match a descending sort of the captured bias-adjusted scores, are unique and in range `[0,127]`; selected weights match the corresponding unbiased sigmoid probability gathers bitwise. The quantized router matrix projection itself has no independent matmul oracle yet.

- [Compressed capture](evidence/2026-12-07-p1-387-layer1-moe-router.tsv.gz).
- [Validation JSON](evidence/2026-12-07-p1-387-validation.json) and [T5500 post-run state](evidence/2026-12-07-p1-387-t5500-state.txt).
- Reproduce with `make test-inkling-layer1-moe-router`; validation also checks the P1.386 archived capture.
- Capture implementation: [C++ graph callback](../../scripts/reference/inkling_layer1_moe_router_capture.cpp); independent router oracle: [Python validator](../../scripts/verify_inkling_layer1_moe_router.py).

The run used CPU0, one inference and batch thread, GPU layers disabled, and an empty CUDA visibility mask. GPU1 remained idle (0%, 0 MiB); GPU0 had 14,855 MiB allocated by another process. No GPU work or performance benchmark was run. This closes only the fixed-prompt router boundary; selected expert matrix operations and complete model inference remain open.
