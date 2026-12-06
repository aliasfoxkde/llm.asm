# P1.233 layer-11 router-weight normalization validation

## Scope

Capture selected router weights, their row sums, epsilon-adjusted denominator and normalized values at recurrent state slots 11, 29 and 41.

## Result

Pinned Inkling source enables weight normalization with epsilon `1e-20`. The captured graph is GET_ROWS → SUM_ROWS → SCALE → DIV, with direct callback ancestry. F64 row-sum maximum errors are `1.0431e-7`, `1.1921e-7` and `1.0431e-7`; the denominator matches F32(sum + epsilon) exactly. Every normalized value matches independently computed F64 division rounded to F32 bitwise. The gathered input weights bridge bitwise to P1.232.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-233-validation.json)
- [Compressed raw callback capture](evidence/2026-12-06-p1-233-norm.tsv.gz)
- [Pinned source/build/run record](evidence/2026-12-06-p1-233-build.txt)
- [Capture source](../../scripts/reference/inkling_ffn_router_weight_norm_capture.cpp)
- [Verifier](../../scripts/verify_inkling_ffn_router_weight_norm_capture.py)
- [Deterministic verifier tests](../../scripts/test_inkling_ffn_router_weight_norm_capture.py)

## Boundary and next work

This validates router-weight normalization on the upstream CPU reference graph only. Expert projections/FFN, `llm.asm` inference, generation, quality, performance, GPU and hybrid execution remain unvalidated. Next atomic task: P1.234 — map the normalized expert weights and current activation into the pre-expert weighting operation.
