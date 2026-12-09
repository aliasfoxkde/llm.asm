# P1.315 — Computed layer-5 state through the CPU FFN branch

## Result

The integrated CPU verifier accepts the hash-pinned P1.314 layer-5 operand capture. It performs two sequential baseline-safe C F32 residual additions to compute `l_out-5`, verifies the result bitwise against P1.293's captured `block_last_raw_state`, and replaces that capture in the three-state FFN stack. The same run also derives the initial token state from the SSE2 BF16 gather path and the current residual from P1.218 operands.

At slots 29 and 41, the normalized state stack, FFN mix, controller, and computed router pipeline pass. The existing selected expert projection, weighted aggregation, recurrent convolution, and replay gates also pass. Router top-k validates all 64 selections at slots 11, 29, and 41.

## Evidence and validation

- Validation manifest: [P1.315 JSON](evidence/2026-12-06-p1-315-validation.json).
- Command: `make test-inkling-layer5-state-mix INKLING_MODEL=...` — passed.
- Ruff and `py_compile` passed for the integrated verifier; `git diff --check` passed.
- CPU only. This was a correctness run and does not report throughput.

## Scope boundary

The layer-5 operands and later route/expert/recurrent references remain reference captures. This is a connected CPU branch, not a full Inkling runtime, GPU run, or performance benchmark. GPU1 remains idle under the P0.7 physical integration and V100 compute-capability gates.

## Next task

P1.316: audit the source ancestry of `l_out-4` and select a bounded next connector toward computing the prior layer state.
