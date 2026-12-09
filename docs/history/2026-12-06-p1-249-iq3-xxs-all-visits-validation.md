# P1.249 — Validate indexed IQ3_XXS projection at all recurrent visits

## Result

The checked indexed API processed all 64 routes at state slots 11, 29 and 41 using each visit’s captured normalized activations and expert IDs. All 442,368 outputs match their corresponding pinned upstream CPU graph captures. The worst absolute error is `7.15e-7`; aggregate RMS error is `5.66e-8` at tolerance `1e-5`. The pinned model and full tensor payload are hashed once; each visit’s packed activation and ID inputs are hashed separately.

The three captures include 36 unique experts in total. The checked API preserves token-major, route-major, output-row ordering at every visit.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-249-validation.json)
- [Build/source record](evidence/2026-12-06-p1-249-build.txt)
- [Quality log](evidence/2026-12-06-p1-249-quality.txt)
- [Verifier](../../scripts/verify_inkling_iq3_xxs_gate_up_row.py)
- [Indexed C API](../../shared/inkling_iq3_xxs_q8_k_runtime.h) and [implementation](../../shared/inkling_iq3_xxs_q8_k_runtime.c)
- [P1.244 graph capture](2026-12-06-p1-244-gate-up-input-bridge.md)

## Boundary and next work

This validates one pinned prompt across the three core layer-11 recurrent visits. It does not establish complete Inkling2Loop inference, adapter execution, generation, quality, performance, GPU or hybrid support. Next: P1.250 — audit the remaining IQ3_XXS projection/runtime integration seam and identify the next safe acceptance gate before claiming the MoE path complete.
