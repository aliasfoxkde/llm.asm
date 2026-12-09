# P1.330 — Computed layers 0–5 through the CPU FFN branch

## Result

The integrated verifier reconstructs `l_out-0` with one baseline-safe C F32 addition from the P1.329 capture. It verifies the result bitwise against layer 1's captured prior state, then substitutes it through the computed layer-1/2/3/4/5 residual chain and connected CPU FFN branch.

At slots 29/41, all six layer outputs match their capture boundaries across 18,432 values per layer. The state mix, controller, normalization, router logits/probabilities/bias/top-k/gather/normalization, expert projection, aggregation, convolution and replay pass. Router selection matches all 64 IDs at slots 11/29/41.

## Evidence and validation

- Validation manifest: [P1.330 JSON](evidence/2026-12-06-p1-330-validation.json).
- Command: `make test-inkling-layer0-state-mix INKLING_MODEL=...` — passed.
- Ruff, Python compilation and Make dry-run passed. Baseline state-mix, router matvec and MoE aggregate operators pass no-VEX/AVX audits.
- CPU-only deterministic validation; no throughput benchmark or GPU run.

## Scope boundary

Embedding, layer-0 attention and FFN execution, full model inference, GPU execution, Qwen4 support and performance remain unvalidated. Several operators and later model states remain capture-backed.

## Next task

P1.331 completed the layer-0 attention/FFN source audit. P1.332 should reconnect the token embedding validation to layer-0 attention input and identify one source-pinned projection to compute independently.
