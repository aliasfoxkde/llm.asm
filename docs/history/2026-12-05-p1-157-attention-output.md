# P1.157 Attention-output and post-convolution residual slice

- **Date:** 2026-12-05
- **Result:** a deterministic synthetic trace connects the post-attention sigmoid gate, scalar output projection, causal post-convolution state update and both residual-block branches.
- **Source:** pinned llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`, [`inkling2.cpp` graph construction](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L350-L430) and [`ggml-cpu` convolution implementation](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp).
- **Implementation:** fixed two-channel synthetic inputs with explicit history and convolution taps. The fixture records gate, gated output, projected output, convolution, post-convolution value, next history and residual/block-save results. A separately compiled C transcription matches all 36 values.
- **Validation:** four focused tests and the combined P1.150–P1.157 scalar suite pass (40 tests). Tests cover both branches, state values, shape/branch rejection and a deliberate expected-value mutation. Python compilation, `make docs-check` and `git diff --check` pass. See [test log](evidence/2026-12-05-p1-157-attention-output-tests.txt) and [docs check](evidence/2026-12-05-p1-157-docs-check.txt).
- **Boundary:** explicit scalar projection placeholder and one-dimensional causal convolution only; no learned projection, model tensor layout, graph execution, model inference or performance claim.
- **Next:** P1.158 — audit primary NVIDIA, Intel and Tinygrad sources for transferable implementation strategies, with maturity and applicability limits documented before optimization work.
