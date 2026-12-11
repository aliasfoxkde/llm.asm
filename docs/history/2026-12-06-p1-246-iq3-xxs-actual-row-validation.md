# P1.246 — Validate actual IQ3_XXS gate/up rows

## Result

The new scalar API was run against actual rows from pinned `blk.11.ffn_gate_up_exps.weight` and the normalized FFN activation captured at P1.244. For state slot 11, token 0, selected route 0 (expert 68), six rows spanning both 1152-element gate/up halves were checked. The model-width activation packs into nine Q8_K blocks. All six scalar outputs match the pinned upstream CPU `MUL_MAT_ID` callback within `2.39e-7` absolute error (fixed tolerance `1e-5`). The model payload, P1.244 trace, packed activation and every selected weight row are hash-pinned in the validation JSON.

The verifier confirms the GGUF tensor type, shape and payload size before reading rows and compiles the operator with AVX/AVX2/FMA/F16C disabled. The upstream callback is the end-to-end reference output; this checks the C row operator against a model-backed result, not full indexed projection coverage.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-246-validation.json)
- [Build and source record](evidence/2026-12-06-p1-246-build.txt)
- [Quality log](evidence/2026-12-06-p1-246-quality.txt)
- [Verifier](../../scripts/verify_inkling_iq3_xxs_gate_up_row.py)
- [Row-dot API](../../shared/inkling_iq3_xxs_q8_k_runtime.h) and [implementation](../../shared/inkling_iq3_xxs_q8_k_runtime.c)
- [P1.244 model capture](2026-12-06-p1-244-gate-up-input-bridge.md) and [trace](evidence/2026-12-06-p1-244-gate-up-input.tsv.gz)

## Boundary and next work

This validates six output rows for one actual token/expert route. It does not validate all 64 routes, the complete IQ3_XXS indexed projection, full model runtime, generation, quality or performance, GPU or hybrid execution. Next: P1.247 — add a bounded multirow IQ3_XXS×Q8_K matvec API and validate all output rows for one model-backed route.
