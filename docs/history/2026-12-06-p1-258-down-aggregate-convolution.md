# P1.258 — Compose down projection, aggregation and recurrent convolution

## Result

Fed the P1.257 actual C down-projection plus weighted aggregate into the existing role/visit-bound C recurrent convolution for layer-11 visits 11, 29 and 41. The convolution verifier accepted the composed aggregate as its current input and compared all 55,296 outputs against an independent scalar causal-convolution reference at `1e-4` tolerance.

Maximum error is `2.8404e-6` at slot 11; slots 29 and 41 are `2.6256e-6` and `2.1012e-6`. Across all three visits, updated history matches the composed input tail, the selected state slice is isolated, other graph slots remain unchanged, and bulk, two-chunk and reset/replay outputs are exact.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-258-validation.json)
- [Integrated verifier](../../scripts/verify_inkling_down_aggregate_convolution.py)
- [Current-input convolution extension](../../scripts/verify_inkling_conv_trace.py)
- [P1.257 down/aggregate composition](2026-12-06-p1-257-down-weighted-aggregate-composition.md)
- [Scalar convolution reference](../../scripts/inkling_conv_reference.py)

## Boundary

This validates a model-backed CPU FFN expert-down-to-recurrent-convolution operator slice. It does not run the rest of the layer/model graph, generation, quality/performance benchmarks, GPU or hybrid scheduling. Next: P1.259 audits the remaining Stage D graph-integration gaps and selects the next connected slice.
