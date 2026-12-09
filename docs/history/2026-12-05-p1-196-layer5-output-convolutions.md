# P1.196 — Model-backed attention-output and FFN-output convolution slices

- **Date:** 2026-12-05
- **Result:** complete; two remaining convolution operators in layer 5 validated against the pinned upstream CPU callback and IQ3_S GGUF.
- **Model:** SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- **Visit:** physical layer 5, pass 0, recurrent state slot 5, fixed prompt `What is 1 + 1?` (8 tokens).
- **Attention output:** `blk.5.attn_post_conv.weight`, F32 `[4,2304]`, planner range `[2048,4352)`, max error `9.5367431640625e-7` against the captured upstream convolution/residual equation (tolerance `1e-5`).
- **FFN output:** `blk.5.ffn_post_conv.weight`, F32 `[4,2304]`, planner range `[4352,6656)`, max error `4.76837158203125e-7` (tolerance `1e-5`).
- **State validation:** each transition updated only its selected channel slice and matched the captured token tail. Dynamic K/V validations were rerun with a sentinel across the complete recurrent row and also left all out-of-slice elements unchanged. P1.195 planner tests establish exact non-overlapping coverage `[0,6656)` for all four named regions across all 24 physical layers.
- **Validation:** static verifier 4 tests; dynamic verifier 5 tests; state-layout suite 5 tests; scalar convolution/state C tests and no-AVX audits pass. Upstream model callbacks ran CPU-only with one thread and zero GPU layers. No benchmark, generation or whole-model inference claim.
- **Evidence:** [attention trace](evidence/2026-12-05-p1-196-attn-post-trace.tsv.gz), [attention validation](evidence/2026-12-05-p1-196-attn-post-validation.json), [FFN trace](evidence/2026-12-05-p1-196-ffn-post-trace.tsv.gz), [FFN validation](evidence/2026-12-05-p1-196-ffn-post-validation.json), [capture logs](evidence/2026-12-05-p1-196-attn-post-capture.txt), and [test logs](evidence/2026-12-05-p1-196-static-verifier-tests.txt).
- **Boundary:** one model-backed layer/visit; complete Inkling graph execution, adapters, generation, quality and performance remain unsupported.
- **Next:** P1.197, a planner-bound C convolution dispatch descriptor that prevents role/offset mismatch at the call boundary (complete).
