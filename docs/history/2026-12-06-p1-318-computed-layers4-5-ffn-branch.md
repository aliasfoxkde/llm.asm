# P1.318 — Computed layer-4 and layer-5 states through CPU FFN branch

## Result

The integrated verifier now consumes both P1.317 layer-4 and P1.314 layer-5 operand captures. It reconstructs `l_out-4` with two sequential baseline-safe F32 additions, verifies it bitwise against the P1.314 `l_out-4` operand, then feeds the computed tensor into the layer-5 residual reconstruction. Computed `l_out-5` matches the P1.293 oracle bitwise and replaces the captured block state in the FFN state mix.

The initial token state and current residual are also computed. At slots 29/41, the normalized state stack and mix, controller, router, expert projection, aggregation, recurrent convolution, and replay validation pass. Router selection checks 64 IDs at each of slots 11/29/41.

## Evidence and validation

- Validation manifest: [P1.318 JSON](evidence/2026-12-06-p1-318-validation.json).
- Command: `make test-inkling-layer4-state-mix INKLING_MODEL=...` — passed.
- Ruff, Python compilation, and `git diff --check` passed. Baseline state-mix and router objects passed no-VEX/AVX audits.
- CPU only; no throughput measurement.

## Scope boundary

Layer-4 operands and layer-5 attention/FFN outputs remain reference-captured. Later routing, expert and recurrent data also remain captures. This is not full model inference, GPU execution, or a performance result. GPU1 remains idle under existing P0.7 and V100 compute-capability gates.

## Next task

P1.319: audit the `l_out-3` producer and its attention-layer metadata before selecting the next smaller connector.
