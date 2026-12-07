# P1.319 — Layer-3 raw block-state source audit

## Result

At layer index 3, the pinned graph remains inside the six-layer residual block. It constructs `ffn_inp-3` from `l_out-2 + attn_out-3`, then constructs `l_out-3` from `ffn_inp-3 + ffn_out-3`. Reconstructing the raw state therefore requires two sequential F32 additions. The model inventory identifies layer 3 as sliding-window attention.

P1.317's hash-pinned capture records `l_out-3` as an ADD with source nodes `ffn_inp-3` and `ffn_out-3`. Its captured values are identical across slots 29 and 41. The smallest next capture is `l_out-2`, `attn_out-3`, and `ffn_out-3`.

## Evidence and validation

- Upstream revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Source, inventory, and capture hashes plus checks: [audit JSON](evidence/2026-12-06-p1-319-audit.json).
- Deterministic command: `make audit-inkling-ffn-layer3-state-source` — passed.

## Scope boundary

This task audits source and capture lineage only. It does not compute layer-3 operands or `l_out-3`, and makes no full-runtime, GPU, or performance claim.

## Next task

P1.320: capture `l_out-2`, `attn_out-3`, and `ffn_out-3`, then reconstruct `l_out-3` and compare it with the P1.317 capture.
