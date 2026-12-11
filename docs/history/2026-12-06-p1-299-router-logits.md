# P1.299 — compute router logits from the branch activation

## Result

Added an opt-in branch validation path that uses the computed learned-norm FFN activation and the verified `blk.11.ffn_gate_inp.weight` payload. The portable scalar `inkling_f32_matvec_apply` kernel computes 128 router logits for each of eight tokens at slots 11, 29, and 41. The shared operator is built with baseline x86 flags and checked for VEX/AVX instructions.

All 3,072 computed logits are within `1e-5` of the pinned upstream capture. Each visit has maximum absolute error `1.4305115e-6`; RMS errors are `4.1985e-7`, `3.3491e-7`, and `3.4079e-7`. The full existing controller/FFN, computed top-k from captured biased scores, indexed projection, aggregation, convolution, and replay validations also pass. Sigmoid probabilities and selection bias remain capture-fed and were not computed in this task.

## Evidence

- [Integrated validation JSON](evidence/2026-12-06-p1-299-validation.json)
- [Router matvec validation adapter](../../scripts/inkling_router_runtime.py)
- [Baseline C F32 matvec](../../shared/inkling_f32_matvec.c)
- [P1.228 reference trace](evidence/2026-12-05-p1-228-router.tsv.gz)
- [Make target](../../Makefile)

## Boundary and next task

This proves the router projection from computed branch activations within the established tolerance, not exact bitwise parity. Next: P1.300 — derive sigmoid router probabilities from the computed logits and compare all values with the pinned gate output; keep selection bias and top-k integration for a later atomic task.
