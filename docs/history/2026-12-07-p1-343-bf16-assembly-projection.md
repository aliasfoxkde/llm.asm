# P1.343 — Baseline-safe BF16 projection operator

Added a typed bounded-row API and NASM implementation for row-major BF16 weights multiplied by source-compatible BF16-rounded F32 activations. The assembly uses scalar SSE-register FP32 operations, validates dimensions and row ranges at the C boundary, and contains no AVX/VEX instructions. A separate C oracle follows the specified rounding and ordered accumulation.

Against the P1.341/P1.342 layer-zero fixture, all 3,072 outputs across eight tokens match the C oracle exactly and match the pinned upstream output within `1.239776611328125e-5` (tolerance `2e-4`). Reconstructed clipping matches all 3,072 `Rcur-0` values within `4.76837158203125e-6` (tolerance `5e-5`). Invalid descriptors and bounded row-range guard values pass.

Validation ran on both the Ryzen 7 5700U development system and the T5500 Xeon X5675. The same baseline x86-64 shared test binary hash (`03470c229c41641f4455e528cbcb74dbb35a9f2eb8c97ca5bef4c6fb410cc007`) passed on both. T5500 GPU1 remained idle; GPU0 stayed at its pre-existing user workload.

- [Validation JSON](evidence/2026-12-07-p1-343-validation.json)
- [T5500 state](evidence/2026-12-07-p1-343-t5500-state.json)
- [Typed API](../../shared/inkling_bf16_runtime.h)
- [Runtime validation](../../shared/inkling_bf16_runtime.c)
- [NASM operator](../../shared/inkling_bf16_matmul.asm)
- [Independent C oracle](../../scripts/reference/bf16_matvec_oracle.c)
- [Model-fixture verifier](../../scripts/verify_inkling_layer0_relative_projection_runtime.py)

The Python scripts extract bounded model payloads and verify parity; they are test and evidence tooling, not inference kernels. This operator is correctness-first and has not been benchmarked or SIMD-tuned. P1.344 measures this fixed workload; P1.345 will evaluate an SSE2 vectorized implementation against the scalar baseline.
