# P1.150 Scalar controller and residual-mixing oracles

- **Date:** 2026-12-05
- **Result:** deterministic synthetic single-token controller and one-query residual-mixing traces match literal expected intermediate values to absolute tolerance `1e-12`.
- **Source:** llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`, `src/models/inkling2.cpp` graph methods `control`, `mix_stack` and `mix`.
- **Implementation:** extended the CPU reference to expose intermediate trace values. Added a JSON fixture with fixed inputs and expected values, plus an independent fixed-input C transcription using double-precision scalar operations. The compiled C oracle matches every fixture scalar.
- **Validation:** nine reference tests pass, including two full trace comparisons, compiled-C agreement and fixture mutation rejection. Python compilation, `make docs-check` and `git diff --check` pass. See [test output](evidence/2026-12-05-p1-150-operator-tests.txt) and [docs check](evidence/2026-12-05-p1-150-docs-check.txt).
- **Boundary:** synthetic scalar math only. This does not compare intermediate values captured from upstream execution and does not validate integrated graph behavior, model quality, adapter execution or inference. Stage D remains incomplete pending convolution/state, attention and routing slices.
- **Next:** P1.151 — source-backed causal convolution and recurrent-state scalar fixtures.
