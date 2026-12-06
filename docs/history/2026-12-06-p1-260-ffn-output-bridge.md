# P1.260 — Validate composed FFN output against captured `ffn_out`

## Result

The P1.258 C operator chain now checks its role/visit-bound convolution output directly against the pinned upstream `ffn_out` capture, in addition to the independent scalar causal-convolution reference. Across slots 11/29/41, all 55,296 output values pass the `0.005` capture tolerance. Maximum absolute error is `5.2744e-4` at slot 11, `3.8147e-6` at slot 29 and `7.8201e-5` at slot 41.

Recurrent state-tail, slice/slot isolation, chunk parity and reset/replay checks remain exact. This completes the connected CPU expert FFN branch through its captured post-convolution result for these three visits.

## Evidence

- [Validation summary](evidence/2026-12-06-p1-260-validation.json)
- [Full P1.258 integrated validation](evidence/2026-12-06-p1-258-validation.json)
- [Integrated verifier](../../scripts/verify_inkling_down_aggregate_convolution.py)
- [Upstream FFN aggregation/output capture](evidence/2026-12-06-p1-237-aggregate.tsv.gz)

## Boundary

The validated result is still one branch of one physical layer across three recurrent visits. It does not join attention outputs, loop-state mixing, model loading or generation in a project graph runtime, and it makes no performance/GPU claim. Next: P1.261 — define a host-side harness contract for joining existing attention/state and FFN slices without making metadata-only tensor views executable.
