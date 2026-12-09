# P1.232 layer-11 router-weight gather validation

## Scope

Trace selected expert IDs into the router-weight gather at state slots 11, 29 and 41, and verify the gathered values against captured sigmoid probabilities.

## Result

The pinned upstream graph constructs `ffn_moe_weights` with `GET_ROWS(probabilities, selected_experts)`. Model-backed callback checks confirm the ID input is the same-run top-k tensor and the probability input reaches the captured sigmoid tensor through shape wrappers. All 64 gathered values at each slot exactly equal the P1.229 probability selected by the P1.231 expert ID. Output is F32 `[1,8,8,1]`.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-232-validation.json)
- [Compressed raw callback capture](evidence/2026-12-06-p1-232-weights.tsv.gz)
- [Pinned source/build/run record](evidence/2026-12-06-p1-232-build.txt)
- [Capture source](../../scripts/reference/inkling_ffn_router_weights_capture.cpp)
- [Verifier](../../scripts/verify_inkling_ffn_router_weights_capture.py)
- [Deterministic verifier tests](../../scripts/test_inkling_ffn_router_weights_capture.py)

## Boundary and next work

This validates router-weight gathering only on the upstream CPU reference graph. It does not validate weight normalization, expert FFN math, `llm.asm` inference, full generation, quality, performance, GPU or hybrid execution. Next atomic task: P1.233 — capture the selected-weight row sum, epsilon handling and normalized weights at all three state slots.
