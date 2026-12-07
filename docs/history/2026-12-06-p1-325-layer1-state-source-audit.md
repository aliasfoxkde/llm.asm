# P1.325 — Layer-1 raw block-state source audit

## Result

The pinned `inkling2.cpp` graph builds `ffn_inp-1 = l_out-0 + attn_out-1`, then `l_out-1 = ffn_inp-1 + ffn_out-1`, preserving sequential F32 additions. Model inventory metadata identifies layer 1 as sliding-window attention; the six-layer residual block therefore does not add an attention residual at this layer.

P1.323's hash-pinned layer-2 operand capture identifies `l_out-1` as an F32 ADD from `ffn_inp-1` and `ffn_out-1`, shape `[2304,8,1,1]`, and confirms identical captured values at slots 29/41.

## Evidence and validation

- Pinned source revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Deterministic audit: `make audit-inkling-ffn-layer1-state-source` — passed.
- Evidence manifest: [P1.325 audit JSON](evidence/2026-12-06-p1-325-audit.json).
- Ruff and Python compilation passed.

## Scope boundary

This is source and capture-lineage verification only. It does not compute layer-1 operands or establish full runtime, GPU execution, or performance.

## Next task

P1.326 completed the layer-1 capture and bitwise reconstruction. P1.327 should feed computed `l_out-1` into the established layer-2/3/4/5 chain and connected CPU branch.
