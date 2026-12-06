# P1.252 — Compose IQ3_XXS projection and SITU

## Result

Composed the baseline-safe IQ3_XXS indexed projection API directly with the scalar C SITU operator. At slots 11/29/41, the chain consumes the captured normalized activation and selected expert IDs, computes all 192 routes (442,368 merged gate/up values), then produces 221,184 SITU outputs. The indexed projection matches the upstream gate/up capture within `7.16e-7` maximum absolute error. Composed SITU outputs match the upstream capture within `1.91e-6` maximum absolute error and `3.15e-8` aggregate RMS error, under the fixed `2e-6` tolerance.

The P1.244-to-P1.240 merged projection bridge remains bitwise. A deterministic synthetic integration test also exercises two tokens, two routes and both C operators in token/route order.

## Evidence

- [Composition validation JSON](evidence/2026-12-06-p1-252-validation.json)
- [Build/source record](evidence/2026-12-06-p1-252-build.txt)
- [Quality log](evidence/2026-12-06-p1-252-quality.txt)
- [Model-backed composition verifier](../../scripts/verify_inkling_iq3_xxs_situ_composition.py)
- [Synthetic composition test](../../scripts/test_inkling_iq3_xxs_situ_composition.py)
- [IQ3_XXS indexed C API](../../shared/inkling_iq3_xxs_q8_k_runtime.h)
- [SITU C API](../../shared/inkling_situ.h)

## Boundary and next work

This composes the gate/up-to-SITU operator edge only; it is still a standalone CPU reference slice. The GGUF catalog/loader, SITU-to-down projection scheduling, router weighting/aggregation into recurrent state, complete model inference, adapter mode, performance, GPU and hybrid remain unsupported/unvalidated. Next: P1.253 — audit the exact SITU output and IQ4_NL down-projection activation quantization/route contract before composing that edge.
