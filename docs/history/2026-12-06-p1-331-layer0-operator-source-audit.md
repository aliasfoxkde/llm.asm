# P1.331 — Layer-0 attention and FFN operator source audit

## Result

The pinned graph source orders layer 0 through input RMSNorm, Q/K/V projections and K/V short convolutions, relative projection/table/sink, attention, the QKV gate, output projection and post-attention convolution. The layer-0 block boundary stores the initial input separately; the FFN then mixes block state, normalizes, runs the MoE, applies post-FFN convolution, and adds to `ffn_inp-0`.

All 20 required layer-0 model tensor shapes/types match the pinned inventory. P1.329 capture confirms F32 attention and FFN outputs with shape `[2304,8,1,1]` at slots 29/41.

## Evidence and validation

- Pinned source revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Command: `make audit-inkling-layer0-operator-sources` — passed.
- Evidence manifest: [P1.331 audit JSON](evidence/2026-12-06-p1-331-audit.json).
- Ruff and Python compilation passed.

## Scope boundary

This validates source order and tensor contracts only. The attention and FFN outputs remain reference-captured; no full runtime, GPU or performance result is established.

## Next task

P1.332: reconnect the existing token-embedding validation to layer-0 attention input and identify one source-pinned projection to compute independently.
