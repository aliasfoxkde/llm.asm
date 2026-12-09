# P1.324 — Computed layers 2–5 through the CPU FFN branch

## Result

The integrated verifier now reconstructs `l_out-2` from the captured `l_out-1`, `attn_out-2`, and `ffn_out-2` operands using two sequential baseline-safe C F32 additions. It checks that result bitwise against layer 3's prior-state operand, then substitutes the computed state through the existing layer-3/4/5 chain and connected CPU FFN branch.

At slots 29 and 41, each reconstructed layer state matches its captured next-layer boundary bitwise across 18,432 values. The connected CPU path passes state mix, control, normalization, router logits/probabilities/bias/top-k/gather/normalization, expert projection, aggregation, convolution, and replay checks. The router selects 64 IDs matching the reference at slots 11, 29, and 41.

## Evidence and validation

- Validation manifest: [P1.324 JSON](evidence/2026-12-06-p1-324-validation.json).
- Command: `make test-inkling-layer2-state-mix INKLING_MODEL=...` — passed.
- `ruff check`, `python3 -m py_compile`, Make dry-run, and the integrated CPU validation passed. Build audits reported no VEX/AVX in the baseline-safe state-mix, router matvec, or MoE aggregate operators.
- This run validates deterministic outputs; it does not measure throughput. No GPU was used.

## Scope boundary

Layer-1 and earlier computation and several attention/FFN operands remain reference-captured. This is not full model inference, GPU execution, or a CPU/GPU benchmark. The current source lineage is Inkling 2 Mini; it does not establish Qwen4-35B-A3B support or performance.

## Next task

P1.325 completed the `l_out-1` source and metadata audit. P1.326 should capture `l_out-0`, `attn_out-1`, and `ffn_out-1`, then reconstruct `l_out-1` against the P1.323 capture.
