# P1.425 — Layer-4 R and sink BF16 projections

**Date:** 2026-12-07. **Result:** project-owned BF16 CPU paths match the captured upstream values.

## Method

The P1.424 graph capture now writes the exact active R and sink BF16 tensor payloads into temporary remote files. The project BF16 library was compiled on T5500 from the existing C runtime, scalar oracle and baseline NASM object with explicit x86-64/no-AVX flags. A standard-library Python harness loads the payloads and captured activation/output tensors and invokes generic project dispatch, explicit SSE2 batch projection and the scalar project reference. The trace is verified against P1.424's content hash before use.

The model is pinned by SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`. R is BF16 `[2304,384]`, payload 1,769,472 bytes; sink is BF16 `[2304,24]`, payload 110,592 bytes.

## Results

| Projection | Values | Generic dispatch max error | Explicit SSE2 max error | Scalar max error | Generic vs SSE2 |
|---|---:|---:|---:|---:|---:|
| R | 3,072 | `1.43e-6` | `1.43e-6` | `8.58e-6` | `0` |
| Sink | 192 | `2.86e-6` | `2.86e-6` | `1.62e-5` | `0` |

The acceptance bound is `2e-4`. The X5675 reports no AVX2 path available; generic dispatch exactly matches explicit SSE2. The NASM BF16 object has no VEX/AVX instructions and the shared runtime has a non-executable GNU stack.

Command: `make test-inkling-layer4-bf16-projections`.

## Limits and evidence

This validates the R/sink projections for the fixed prompt and initial state only. No runtime GGUF loader binding, cache mutation, generation, GPU execution, full model runtime, or performance improvement is claimed. Temporary model weight payloads are not stored in the repository; only their SHA-256, sizes, and the validation summary are committed.

- [Validation](evidence/2026-12-07-p1-425-validation.json)
- [T5500 execution state](evidence/2026-12-07-p1-425-t5500-state.txt)
- [P1.424 graph capture](evidence/2026-12-07-p1-424-relative-logits.tsv.gz)
- [BF16 runtime API](../../shared/inkling_bf16_runtime.h)
- [Verifier](../../scripts/verify_inkling_layer4_bf16_projections.py)

**Next:** P1.426 — capture layer-4 fused attention inputs/output and validate against the dense source-order reference.
