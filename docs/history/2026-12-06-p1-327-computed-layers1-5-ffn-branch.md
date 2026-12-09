# P1.327 — Computed layers 1–5 through the CPU FFN branch

## Result

The integrated verifier reconstructs `l_out-1` from P1.326's three captured operands using two sequential baseline-safe C F32 additions. It checks the result bitwise against layer 2's captured prior state, then substitutes the computed value through the layer-2/3/4/5 chain and connected CPU FFN branch.

At slots 29/41, all five reconstructed layer outputs match their captured boundaries across 18,432 values each. State mixing, controller, normalization, router logits/probabilities/bias/top-k/gather/normalization, expert projection, aggregation, convolution and replay pass. Router selection matches all 64 IDs at slots 11/29/41.

## Evidence and validation

- Validation manifest: [P1.327 JSON](evidence/2026-12-06-p1-327-validation.json).
- Command: `make test-inkling-layer1-state-mix INKLING_MODEL=...` — passed.
- Ruff, Python compilation and Make dry-run passed. Baseline state-mix, router matvec and MoE aggregate operators pass no-VEX/AVX audits.
- CPU-only deterministic validation; no throughput benchmark or GPU run.

## Scope boundary

Layer 0 and earlier graph computation and some operands remain uncomputed or reference-captured. This is not full Inkling inference, GPU execution, Qwen4 validation, or a performance result.

## Next task

P1.328 completed the `l_out-0` and embedding/residual ancestry audit. P1.329 should capture `ffn_inp-0` and `ffn_out-0`, then reconstruct `l_out-0` against P1.326.
