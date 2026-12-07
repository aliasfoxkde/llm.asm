# P1.316 — Layer-4 raw block-state source audit

## Result

At layer index 4, the pinned graph is inside the six-layer residual block. It builds `ffn_inp-4` from `l_out-3 + attn_out-4`, then builds `l_out-4` from `ffn_inp-4 + ffn_out-4`. Reconstruction therefore uses two sequential F32 additions. The pinned tensor inventory identifies layer 4 as sliding-window attention.

P1.314's hash-pinned trace records `l_out-4` as an ADD with source nodes `ffn_inp-4` and `ffn_out-4`. The values are identical across slots 29 and 41. The smallest next capture is `l_out-3`, `attn_out-4`, and `ffn_out-4`.

## Evidence and validation

- Upstream revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Source, inventory and capture hashes, assertions and result: [audit JSON](evidence/2026-12-06-p1-316-audit.json).
- Deterministic command: `make audit-inkling-ffn-layer4-state-source` — passed.

## Scope boundary

This task audits source and capture lineage only. It does not compute layer-4 operands or `l_out-4`, and makes no full-runtime, GPU, or performance claim.

## Next task

P1.317: capture `l_out-3`, `attn_out-4`, and `ffn_out-4`, then reconstruct `l_out-4` and compare it with the P1.314 capture.
