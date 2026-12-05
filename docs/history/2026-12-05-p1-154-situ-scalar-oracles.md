# P1.154 Scalar SITU activation oracles

- **Date:** 2026-12-05
- **Result:** synthetic gate/up activation vectors pass for both bounded and passthrough up branches.
- **Source:** llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`, [`llama-graph.cpp` LLM_FFN_SITU](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L2636-L2656): `beta*tanh(gate/beta)*sigmoid(gate)`, optionally multiplied by `linear_beta*tanh(up/linear_beta)` when linear beta is positive.
- **Implementation:** scalar Python trace and JSON fixture cover bounded gate, sigmoid gate, gate activation, bounded/passthrough up projection and final elementwise output. An independent compiled C double-precision transcription matches all values.
- **Validation:** four tests pass, including both beta branches, malformed shapes/parameters, fixture mutation and C agreement. Python compilation, `make docs-check` and `git diff --check` pass. See [tests](evidence/2026-12-05-p1-154-situ-tests.txt) and [docs check](evidence/2026-12-05-p1-154-docs-check.txt).
- **Boundary:** synthetic elementwise activation only; no expert projection tensors, quantized weights, model graph or inference.
- **Next:** P1.155 — compose the validated scalar controller, attention, convolution/state, residual mixing, routing and SITU primitives in one source-ordered synthetic physical-layer trace.
