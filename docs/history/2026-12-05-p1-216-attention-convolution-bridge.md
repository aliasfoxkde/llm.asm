# P1.216 — Attention output projection to recurrent convolution bridge

## Result

Matched all 18,432 Q8_0 output-projection values at each layer-11 pass bit-for-bit with the `current_hex` values captured at the corresponding `attn_post_conv` input in P1.202. This establishes that the projection validated in P1.215 feeds the same convolution inputs validated by P1.202/P1.203.

| Pass | State slot | Projection/convolution input | Existing convolution max error |
|---:|---:|---|---:|
| 0 | 11 | bitwise equal | 4.7684e-7 |
| 1 | 29 | bitwise equal | 4.7684e-7 |
| 2 | 41 | bitwise equal | 2.3842e-7 |

Both prior state-validation artifacts confirm the role slice `[2048,4352)` remains isolated; P1.203 confirms one recurrent state allocation preserves state across the three visits.

## Provenance and validation

- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- P1.215 projection capture: [raw trace](evidence/2026-12-05-p1-215-output-projection.tsv.gz) and [validation](evidence/2026-12-05-p1-215-validation.json).
- P1.202 convolution captures: [pass 0](evidence/2026-12-05-p1-202-layer11-attn-pass0.tsv.gz), [pass 1](evidence/2026-12-05-p1-202-layer11-attn-pass1.tsv.gz), and [pass 2](evidence/2026-12-05-p1-202-layer11-attn-pass2.tsv.gz).
- Stateful convolution checks: [P1.202](evidence/2026-12-05-p1-202-shared-visit-validation.json) and [P1.203](evidence/2026-12-05-p1-203-cross-pass-state-validation.json).
- Bridge verifier: `scripts/verify_inkling_attn_conv_bridge.py`; [machine result](evidence/2026-12-05-p1-216-validation.json), [console result](evidence/2026-12-05-p1-216-validation.txt).

## Boundary

This connects the validated attention output projection to the already validated stateful convolution path using deterministic captures. It does not execute the complete `llm.asm` model graph or establish generation, adapter quality, performance, GPU or hybrid support.

## Next task

P1.217 — audit source and model-backed graph contracts from `attn_out` through block residual handling to `ffn_inp`; identify the next bounded operator capture.
