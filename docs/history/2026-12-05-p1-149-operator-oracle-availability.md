# P1.149 Inkling operator-oracle availability

- **Date:** 2026-12-05
- **Result:** pinned upstream source defines the stage-D equations and operation order, but the checked upstream fixture exposes only token IDs and final top-k logits. No intermediate numeric outputs for attention, convolution/recurrent state, residual mixing or routing are currently available in repository evidence.
- **Sources:** exact llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`; see [availability assessment](../research/2026-12-05-inkling-operator-oracle-availability.md), upstream [`inkling2.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp) and [`inkling2-loop.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2-loop.cpp).
- **Decision:** stage D remains gated. Create deterministic scalar reference fixtures in small, source-pinned slices before graph operators or optimized kernels. Existing P1.18 controller reference is useful but is not an upstream intermediate-output comparison.
- **Next:** P1.150 — deterministic controller and residual-mixing scalar fixtures; later tasks cover convolution/state, attention and top-8 routing.
