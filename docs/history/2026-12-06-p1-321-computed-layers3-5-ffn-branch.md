# P1.321 — Computed layers 3–5 through the CPU FFN branch

## Result

The integrated verifier now reconstructs layer-3 state from the P1.320 operands and requires it to match the P1.317 layer-4 prior operand bitwise. It then uses computed `l_out-3` to compute `l_out-4`, validates that against the P1.314 layer-5 prior operand, and uses computed `l_out-4` to compute `l_out-5`. All three computed states replace their captures in the FFN state mix. The initial token state and current residual are also computed.

At slots 29/41, state normalization/mix, controller, router logits/probabilities/bias/top-k/gather/normalization, expert projection, aggregation, recurrent convolution and replay pass. Router selection checks 64 IDs at each of slots 11, 29, and 41.

## Evidence and validation

- Validation manifest: [P1.321 JSON](evidence/2026-12-06-p1-321-validation.json).
- Command: `make test-inkling-layer3-state-mix INKLING_MODEL=...` — passed.
- Ruff, Python compilation, documentation checks, and `git diff --check` passed. Baseline operator audits passed.
- CPU only; no throughput measurement.

## Scope boundary

Layer-3 operands, layer-4 attention/FFN operands, layer-5 attention/FFN outputs, and downstream route/expert/recurrent references remain captures. This is not full Inkling inference, GPU execution, or a benchmark. GPU1 remains gated and idle.

## Next task

P1.322: audit `l_out-2` ancestry and attention metadata to select the next prior-layer connector.
