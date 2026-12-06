# P1.254 — Compose IQ3_XXS, SITU and IQ4_NL down operators

## Result

The verifier feeds the captured normalized FFN inputs through the actual layer-11 IQ3_XXS indexed projection, applies the in-tree C SITU operator, then calls the indexed IQ4_NL down dispatcher with actual GGUF weights. It covers the 8-token × 8-route selection at state slots 11, 29 and 41.

All 192 routes and 442,368 down-projection values pass. The SITU values match the pinned capture within `1.9074e-6` (threshold `2e-6`); each visit's activation bytes and selected expert IDs match the P1.185 route capture bitwise. The IQ4_NL dispatcher result matches the pinned upstream CPU trace with maximum absolute error `2.9953e-4` and aggregate RMS `5.6777e-6` (threshold `0.005`). The actual IQ3_XXS and IQ4_NL tensor hashes and source capture hashes are in the validation JSON.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-254-validation.json)
- [Build/source record](evidence/2026-12-06-p1-254-build.txt)
- [Quality log](evidence/2026-12-06-p1-254-quality.txt)
- [Verifier](../../scripts/verify_inkling_iq3_situ_iq4_down_composition.py)
- [P1.244 gate/up input](evidence/2026-12-06-p1-244-gate-up-input.tsv.gz), [P1.240 SITU output](evidence/2026-12-06-p1-240-situ.tsv.gz), and local P1.185 route capture `../../build/p1-185-alltoken-projection-routes.tsv.gz`

## Boundary

This is a connected model-backed CPU operator chain. It does not provide GGUF catalog binding, a graph loader/scheduler, router weighting and aggregation into recurrent state, full model inference, generation quality or performance measurements. No GPU work was done. Next: P1.255 audits weighted MoE aggregation and its recurrent FFN handoff.
