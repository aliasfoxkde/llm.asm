# P1.198 — Graph visit-bound convolution dispatch

- **Date:** 2026-12-05
- **Result:** complete; convolution dispatch now carries a checked graph visit and derives its state slot from the validated loop topology.
- **Mapping:** the C descriptor implements the pinned prelude/core/suffix mapping for 24 physical layers and three core passes (48 state slots). It rejects out-of-range visits, invalid prelude/suffix passes, incorrect core pass slots and overflow. The apply API accepts no independent slot argument.
- **Attention mode:** full-attention K/V visits require dynamic taps; sliding-window K/V and attention/FFN post-convolution visits reject dynamic taps.
- **Model validation:** all five P1.192–P1.196 captures pass through `inkling_conv_apply_visit`; each C visit role/range/state slot matches the Python graph and slice planners. Numerical errors are unchanged and remain within prior tolerances.
- **Tests:** C slice/visit suite passes with no AVX instructions; loop-reference and graph-plan tests pass; static verifier 4/4 and dynamic verifier 5/5 pass.
- **Evidence:** [C/visit and graph-plan tests](evidence/2026-12-05-p1-198-visit-dispatch-tests.txt), [model-backed validations](evidence/2026-12-05-p1-198-model-dispatch-validation.txt), [verifier tests](evidence/2026-12-05-p1-198-verifier-tests.txt), [documentation checks](evidence/2026-12-05-p1-198-docs-check.txt), and refreshed P1.192–P1.196 JSON with `graph_visit_bound_c_dispatch: true`.
- **Boundary:** this binds convolution only. Controller, attention, residual mixing, MoE and other graph operations are not integrated; no full inference or performance claim.
- **Next:** P1.199, validate repeated model-backed convolution transitions with pass-specific state and reset/continuity checks.
