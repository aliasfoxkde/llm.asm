# P1.156 Scalar Q/K clipping and QKV gate oracles

- **Date:** 2026-12-05
- **Result:** deterministic per-row Q/K clipping with optional Q scale and post-attention sigmoid QKV gate match independent C values.
- **Source:** llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`, [`inkling2.cpp` clip](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L164-L172) and [`build_layer` Q/K clip and QKV gate](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L350-L385).
- **Implementation:** scalar Python traces and a JSON fixture record optional per-channel scaling, row L2 norm, threshold clamp, sigmoid gate and elementwise gated output. Independent compiled C transcription matches all 26 values.
- **Validation:** four focused tests pass. The combined P1.150–P1.156 scalar suite passes 37 tests, including independent compiled-C comparisons, shape/parameter checks and fixture mutation checks. Python compilation, `make docs-check` and `git diff --check` pass. See [combined tests](evidence/2026-12-05-p1-156-operator-tests.txt) and [docs check](evidence/2026-12-05-p1-156-docs-check.txt).
- **Boundary:** synthetic vectors only; does not include model-specific projections, per-head tensor layouts, full attention state, post-convolution or residual-block execution.
- **Next:** P1.157 — compose attention output gate, output projection placeholder, post-convolution state and block residual handling in a synthetic source-order fixture.
