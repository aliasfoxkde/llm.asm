# P1.322 — Layer-2 raw block-state source audit

## Result

At layer index 2, the pinned graph remains inside the six-layer residual block. It forms `ffn_inp-2` from `l_out-1 + attn_out-2`, then forms `l_out-2` from `ffn_inp-2 + ffn_out-2`. The raw state is reconstructed by two sequential F32 additions. The model inventory identifies layer 2 as sliding-window attention.

P1.320's hash-pinned capture records `l_out-2` as an ADD from `ffn_inp-2` and `ffn_out-2`; the captured values match across slots 29/41. The next smallest capture is `l_out-1`, `attn_out-2`, and `ffn_out-2`.

## Evidence and validation

- Upstream revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Source, inventory and capture pins with assertions: [audit JSON](evidence/2026-12-06-p1-322-audit.json).
- Deterministic command: `make audit-inkling-ffn-layer2-state-source` — passed.

## Scope boundary

This task audits source and capture lineage only. It does not compute layer-2 operands or `l_out-2`, and makes no full-runtime, GPU, or performance claim.

## Next task

P1.323: capture `l_out-1`, `attn_out-2`, and `ffn_out-2`, then reconstruct `l_out-2` and compare it with the P1.320 capture.
