# P1.238 connected FFN MoE-to-convolution validation

## Scope

Join the model-backed top-k expert aggregation to the static FFN short-convolution input, validate the existing checked C convolution transition, and verify the resulting FFN output equation for layer-11 visits 11, 29 and 41.

## Result

The P1.237 `ffn_moe_out` aggregate matches each pinned P1.202 FFN convolution input bitwise. The existing role- and visit-bound scalar C API was rerun for all three model-backed traces. It checks filter bytes against the hash-verified model payload, convolution residual arithmetic, state history tail, state-slice isolation, bulk/chunk parity, reset replay and nonselected state slots. Maximum error against upstream raw convolution is `9.5367431640625e-7` at slot 11 and `4.76837158203125e-7` at slots 29 and 41.

For each visit, all 18,432 captured `ffn_out` values match the F32 sequence `(current + captured_convolution) * (1/sqrt(5))` bitwise. This checks the model's residual add and static-convolution scaling on the exact aggregated current input.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-238-validation.json)
- [Build and source record](evidence/2026-12-06-p1-238-build.txt)
- [Composition verifier](../../scripts/verify_inkling_ffn_conv_composition.py)
- [Deterministic tests](../../scripts/test_inkling_ffn_conv_composition.py)
- [P1.237 aggregated model capture](evidence/2026-12-06-p1-237-aggregate.tsv.gz)
- [P1.202 FFN pass 0 trace](evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz), [pass 1](evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz), [pass 2](evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz)

## Boundary and next work

This is a connected set of pinned upstream callback captures and the project scalar convolution oracle, not complete `llm.asm` model inference. Generation, quality, end-to-end performance, GPU execution and hybrid scheduling remain unvalidated. Next: P1.239 — audit the remaining expert execution operators and choose the next bounded capture from explicit graph coverage.
