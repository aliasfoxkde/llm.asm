# Pinned ggml CPU state-mix arithmetic

## Scope

Trace the source-ordered CPU arithmetic behind the later-pass state-mix capture produced from ggml revision `171527522610996f5f0acf12334e185156ca8f44`. This investigation supports P1.276 and does not claim parity with the capture’s identified native AVX2/FMA build configuration (recorded in [P1.277](../history/2026-12-06-p1-277-capture-provenance.md)).

## Findings

At the pinned revision, `ggml_compute_forward_soft_max_f32` in `ggml/src/ggml-cpu/ops.cpp` copies the score row to temporary storage, applies the F32 scale, computes the maximum, calls `ggml_vec_soft_max_f32`, and scales the exponentials by the reciprocal of the sum. See the [pinned CPU softmax implementation](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp#L5938-L6050).

The pinned `ggml_vec_dot_f32` has architecture-specific SIMD paths, including F32 FMA accumulation and horizontal reduction. Its scalar fallback evaluates each `x[i] * y[i]` in F32, then widens that product to `ggml_float` for accumulation. See the [pinned vector implementation](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/vec.cpp#L11-L150). `ggml_vec_soft_max_f32` also uses architecture-specific vector exponential/reduction paths before a scalar tail ([pinned implementation](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/vec.cpp#L704-L790)).

The llm.asm baseline-safe operator previously widened both factors before multiplication. P1.276 changes dot products and weighted reductions to round the product in F32 before double accumulation, matching the pinned scalar fallback's product order. Its test now asserts exact parity with that scalar arithmetic. The operator remains without AVX instructions.

After this correction, model-backed slot 29/41 scores, probabilities, and mix values remain within the existing reference tolerances. The full chain's weighted activations still differ from captures by up to `1.4305e-6`; the P1.275 bytewise FFN input bridge therefore remains closed. P1.277 subsequently established the capture host and native build flags: AMD Ryzen 7 5700U, `GGML_NATIVE=ON`, `-march=native`, and one inference thread. The actual SIMD reduction path still needs a separately validated llm.asm implementation.

## Conclusion and next step

P1.276 established the source-backed scalar product order and applied it. It did not establish bitwise parity with the captured SIMD execution. P1.277 identifies the capture producer's CPU/ISA/compiler configuration. P1.278 implements and validates a runtime-dispatched AVX2/FMA path, including bytewise capture parity for probabilities, mix, and controller outputs. Do not relax the FFN bridge based only on the small observed absolute error.

## Evidence

- [P1.276 operator validation](../history/evidence/2026-12-06-p1-274-validation.json)
- [P1.276 chain recheck](../history/evidence/2026-12-06-p1-276-chain-validation.json)
- [P1.263 pinned captures](../history/evidence/2026-12-06-p1-263-multivisit.tsv.gz)
- [P1.275 composition audit](../history/2026-12-06-p1-275-state-mix-chain-audit.md)
