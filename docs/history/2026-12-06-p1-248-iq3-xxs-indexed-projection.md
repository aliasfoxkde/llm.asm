# P1.248 — Validate IQ3_XXS indexed expert projection

## Result

Added `inkling_iq3_xxs_project_indexed`, a bounded scalar indexed projection API that consumes a rank-3 IQ3_XXS tensor, token-major expert IDs and prepacked per-token Q8_K activation blocks. It validates exact GGUF tensor and Q8 byte sizes, dimensions, output capacity, top-k bounds and every selected expert ID. Output ordering follows the pinned GGML callback: token-major, then route, then output row.

The model-backed run projected all 64 layer-11 routes for eight tokens (27 unique selected experts), validating all 147,456 outputs against the P1.244 upstream CPU callback. Maximum absolute error is `4.77e-7`; RMS error is `6.39e-8` at tolerance `1e-5`. Model, capture, full tensor payload, activation pack and selected-ID hashes are pinned in the result.

The first test pass exposed route/token output ordering ambiguity in the callback shape. The implementation and API contract were corrected to match the actual token-major selected-ID/output sequence, and a two-token/two-route deterministic test now pins that ordering and rejects out-of-range experts.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-248-validation.json)
- [Build/source record](evidence/2026-12-06-p1-248-build.txt)
- [Quality log](evidence/2026-12-06-p1-248-quality.txt)
- [Indexed API and row kernel](../../shared/inkling_iq3_xxs_q8_k_runtime.h), [implementation](../../shared/inkling_iq3_xxs_q8_k_runtime.c)
- [Deterministic synthetic tests](../../scripts/test_inkling_iq3_xxs_q8_k_runtime.py)
- [Model-backed verifier](../../scripts/verify_inkling_iq3_xxs_gate_up_row.py)
- [P1.244 graph capture](2026-12-06-p1-244-gate-up-input-bridge.md)

## Boundary and next work

All 64 indexed routes for the first layer-11 pass are covered. The other two recurrent visits, full Inkling runtime, generation, quality/performance, GPU and hybrid remain unvalidated. Next: P1.249 — validate all routes across the remaining state slots 29 and 41 using their matching model-backed activations, IDs and outputs.
