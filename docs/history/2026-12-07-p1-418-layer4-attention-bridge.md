# P1.418 — Layer-3 to layer-4 attention bridge

The T5500 CPU capture ties layer-4 current state to P1.417 `l_out-3` bitwise. RMSNorm max error is `3.81e-6`; softmax max error is `5.96e-8`; the weighted state mix and Q/K/V normalized projection inputs are exact. Raw attention scores match exactly under a source-faithful implementation of the pinned GGML F32 SSE dot: eight groups of four accumulators, 32-element steps, and no FMA on the Xeon X5675. This replaced the inherited sequential-F32 oracle, which produced a false failure on a low-magnitude score.

- [Machine-readable validation](evidence/2026-12-07-p1-418-validation.json)
- [Compressed graph capture](evidence/2026-12-07-p1-418-attention-bridge.tsv.gz)
- [T5500 CPU/GPU state](evidence/2026-12-07-p1-418-t5500-state.txt)
- Reproduce with `make test-inkling-layer4-attention-bridge`.
- Implementation: [capture](../../scripts/reference/inkling_layer4_attention_bridge_capture.cpp), [verifier](../../scripts/verify_inkling_layer4_attention_bridge.py).

The verifier pins the GGML vector and SIMD source hashes and models the T5500 X5675 execution path. Quantized Q/K/V projections, full runtime, generation, GPU and performance remain open. Python is used only for offline trace/reference checking.
