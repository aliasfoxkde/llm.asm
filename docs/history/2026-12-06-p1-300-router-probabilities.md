# P1.300 — compute router sigmoid probabilities

## Result

Added baseline C `inkling_sigmoid_f32_apply`, transcribing the pinned GGML CPU expression `1.f / (1.f + expf(-x))`. The validator checks the pinned upstream revision and source expression, then applies the operator to logits computed from the branch activation and verified catalog router matrix.

Across slots 11, 29, and 41, all 3,072 probabilities are within `5e-7` of P1.229. The maximum absolute error is `1.1920929e-7` at each slot; RMS errors are `1.8275e-8`, `2.1711e-8`, and `2.0925e-8`. The synthetic C tests cover the source expression, non-finite input rejection, output preservation, and overlap rejection. The focused router-only run uses the computed branch activation and skips downstream expert work that P1.297/P1.299 already validated.

## Evidence

- [Integrated validation JSON](evidence/2026-12-06-p1-300-validation.json)
- [C sigmoid operator](../../shared/inkling_sigmoid.c) and [header](../../shared/inkling_sigmoid.h)
- [Deterministic tests](../../scripts/test_inkling_sigmoid.py)
- [Router calculation adapter](../../scripts/inkling_router_runtime.py)
- [Make target](../../Makefile)

## Boundary and next task

This computes logits and sigmoid probabilities only. Selection bias remains capture-fed, and top-k continues to use the P1.231 biased-score sidecar. No GPU or performance result is claimed. Next: P1.301 — add the catalog-bound expert-selection bias to computed probabilities and measure score error against P1.230 before replacing captured routes.
