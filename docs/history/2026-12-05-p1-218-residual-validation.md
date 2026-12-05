# P1.218 — Layer-11 post-attention residual addition

## Result

Captured the previous layer output (`l_out-10/28/40`), current `attn_out-11/29/41`, and resulting `ffn_inp-11/29/41` from one pinned upstream CPU context. The F32 ADD results match an independent F64 sum rounded to F32 bit-for-bit for all 18,432 values at each of slots 11, 29, and 41. Maximum absolute error is zero for every visit.

The tracer also verifies `ffn_inp` is an ADD whose source pointers are exactly the prior `l_out` and corresponding `attn_out` callback outputs.

## Provenance and validation

- Pinned llama.cpp revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Prompt: `What is 1 + 1?` (8 tokens), CPU-only, one thread, zero GPU layers.
- Capture host: SWARMONE Debian 13, AMD Ryzen 7 5700U; not either target.
- Capture source: `scripts/reference/inkling_ffn_residual_capture.cpp`; verifier: `scripts/verify_inkling_ffn_residual.py`.
- Evidence: [validation JSON](evidence/2026-12-05-p1-218-validation.json), [compressed operands/results](evidence/2026-12-05-p1-218-residual.tsv.gz), [capture log](evidence/2026-12-05-p1-218-capture.log.gz), and [build/run provenance](evidence/2026-12-05-p1-218-build.txt).

## Boundary

This validates the `attn_out` residual addition at three core visits. The subsequent cross-layer `mix`, FFN normalization/MoE, full runtime, generation, adapter behavior, semantic quality, target benchmark, GPU, and hybrid scheduling are not validated.

## Next task

P1.219 — audit and capture-feasibility review for the cross-layer mix that consumes `ffn_inp` and `blocks` before FFN normalization/MoE. Specify exact source operations, callback contracts, and a bounded arithmetic-validation slice.
