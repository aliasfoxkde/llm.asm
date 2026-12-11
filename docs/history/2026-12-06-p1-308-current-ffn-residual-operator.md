# P1.308 computed current raw FFN residual

## Scope

Compute the current layer-11 FFN residual stream from its source-defined operands and compare the result with the P1.293 raw FFN mix-state capture.

## Implementation and result

Added a failure-atomic baseline scalar C F32 elementwise add with pointer, size, overlap, non-finite-input and non-finite-result checks. The verifier uses P1.218's captured `prior_l_out` and `attn_out` operands at state slots 29 and 41, computes `ffn_inp`, and compares against P1.293's `current_raw_state`. All 36,864 values match bitwise. This makes the current residual sum source-derived in the validation chain; both operands remain capture-fed.

## Validation

- `make test-inkling-residual-add-kernel` — 3 synthetic tests passed.
- `make test-inkling-residual-add` — passed at slots 29 and 41; the shared library passed the no-VEX/AVX audit.
- Targeted Ruff and Python byte compilation — passed.
- `make docs-check` and `git diff --check` — passed after the final task/history update.

## Boundary and next step

The prior-layer output and attention output are still captures, as are the other two raw FFN mix-state entries. This is not full model inference, GPU execution or performance evidence. Next atomic task: P1.309 — use the computed current raw residual in the FFN mix stack while keeping captured tensors as independent oracles.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-308-validation.json)
- [P1.218 residual operands](evidence/2026-12-05-p1-218-residual.tsv.gz)
- [P1.293 raw FFN state reference](evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz)
- [C operator](../../shared/inkling_residual_add.c) and [tests](../../scripts/test_inkling_residual_add.py)
