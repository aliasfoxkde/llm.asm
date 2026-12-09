# P1.309 computed current residual in the FFN mix stack

## Scope

Replace the captured current raw FFN mix-state operand with the P1.308 C-computed residual and verify the composed state mix and downstream CPU branch.

## Implementation and result

Added `--compute-current-raw-residual` to the integrated branch verifier and `make test-inkling-current-residual-mix`. The verifier loads the pinned P1.218 residual captures, computes `l_out + attn_out` with the checked C operator, requires bitwise equality with P1.293 `current_raw_state`, then uses that computed array alongside the two captured block states to perform the raw-state RMS and learned FFN residual mix. The normalized stack, probabilities, mixed output, controller outputs, RMS and learned norm weighting match their pinned references bitwise at slots 29 and 41. The computed router and expert operator chain continues through projection, weighted aggregation, convolution and replay.

## Validation

- `make test-inkling-current-residual-mix INKLING_MODEL=/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` — passed; runtime shared libraries passed no-VEX/AVX audits.
- Targeted Ruff and Python byte compilation — passed.
- `make docs-check` and `git diff --check` — passed after the final task/history update.

## Boundary and next step

The two earlier block-state values and the residual operands remain captures. This remains a model-backed CPU operator chain, not full inference, generation, quality, GPU or performance evidence. Next atomic task: P1.310 — audit the remaining raw block-state producers and choose the next source-derived input.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-309-validation.json)
- [P1.218 residual operands](evidence/2026-12-05-p1-218-residual.tsv.gz)
- [P1.293 raw FFN state oracle](evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz)
- [Integrated verifier](../../scripts/verify_inkling_control_norm_ffn_branch.py)
