# P1.264 later-pass control-to-RMS join audit

## Result

Compared P1.263's same-run later-pass control output with the archived P1.225 `norm_input` values at state slots 29 and 41. All 18,432 F32 values at each visit match bytewise, for 36,864 values total. Both traces identify the pinned source revision, eight-token prompt, matching model hash, and visit names.

P1.225 independently validates RMS arithmetic, P1.226 validates learned norm weighting, and P1.261 bridges the normalized weighted activation into the C FFN branch. The evidence forms a transitive correctness chain, but the current P1.261 command consumes fixed P1.226/P1.244 files and does not first check the new P1.263 trace.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-264-validation.json)
- [Quality checks](evidence/2026-12-06-p1-264-quality.txt)
- [Auditor](../../scripts/audit_inkling_control_norm_join.py)
- [P1.263 later-pass trace](evidence/2026-12-06-p1-263-multivisit.tsv.gz)
- [P1.225 RMS trace](evidence/2026-12-05-p1-225-norm.tsv.gz)

## Next task

P1.265 composes the P1.263/P1.264 trace checks with the existing P1.261 C FFN branch harness. It must retain all current pinned-input checks, route/output parity, and recurrent-state assertions. This remains a CPU branch harness, not a full model runtime.
