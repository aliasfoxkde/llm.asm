# P1.247 — Validate a full IQ3_XXS expert row range

## Result

The bounded multirow `inkling_iq3_xxs_project_range` API processed all 2,304 output rows for layer 11, token 0, selected route 0 (expert 68), using the P1.244 activation packed into nine Q8_K blocks. Every result matches the corresponding output in the pinned upstream CPU `MUL_MAT_ID` callback within `3.58e-7` maximum absolute error (tolerance `1e-5`). The GGUF model, capture, activation and selected expert-slice hashes are recorded in the validation JSON.

This exercises the full 2,030,688-byte selected expert matrix slice through the typed range checks and actual row loop. The fixed-size result summary includes boundary rows and the worst-error row; validation compares all 2,304 outputs.

## Evidence

- [Full-row validation JSON](evidence/2026-12-06-p1-247-validation.json)
- [Build/source record](evidence/2026-12-06-p1-247-build.txt)
- [Quality log](evidence/2026-12-06-p1-247-quality.txt)
- [Verifier with full-range mode](../../scripts/verify_inkling_iq3_xxs_gate_up_row.py)
- [P1.245 bounded API](../../shared/inkling_iq3_xxs_q8_k_runtime.h)
- [Pinned P1.244 graph input/capture](2026-12-06-p1-244-gate-up-input-bridge.md)

## Boundary and next work

One token and one selected expert route are validated end to end across all output rows. The remaining eight-token/eight-route indexed projection composition, full Inkling runtime, generation, quality/performance, GPU and hybrid remain unvalidated. Next: P1.248 — compose the Q8_K packer, expert selection and row-range projection across all 64 captured layer-11 routes.
