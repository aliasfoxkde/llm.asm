# P1.162 Attention clipping-to-residual scalar slice

- **Date:** 2026-12-05
- **Source:** pinned llama.cpp `inkling2.cpp` attention construction, including rowwise Q/K clipping, relative-bias/sink attention, QKV gate, post-convolution and residual branch ([source lines](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L1617-L1680)); causal convolution semantics follow pinned GGML CPU implementation.
- **Result:** a one-query/one-channel fixture composes scaled Q clipping, two independently clipped keys, one-head relative-bias attention with learned-sink subtraction and zero sink, sigmoid QKV gating, scalar projection placeholder, one-token causal post-convolution, two-element updated history and both residual branches.
- **Independent oracle:** a separately compiled C double-precision transcription matches all 56 expected scalar values to 1e-12.
- **Validation:** four focused tests pass; the combined P1.150–P1.162 scalar suite passes 48 tests, including compiled-C comparisons, state/branch/shape and mutation checks. Python compilation, `make docs-check` and `git diff --check` pass. See [test log](evidence/2026-12-05-p1-162-attention-residual-tests.txt).
- **Boundary:** synthetic one-query/one-channel equation trace with explicit scalar projection placeholder. It does not validate learned matrix projections, multi-head tensor layouts, layer graph state, full model inference, quality or performance.
- **Next:** P1.163 — map the completed scalar oracles to the Inkling Stage-D graph/tensor gate and identify remaining integration evidence.
