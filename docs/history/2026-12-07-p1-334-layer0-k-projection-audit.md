# P1.334 — Layer-0 K projection contract audit

## Result

Pinned upstream source and the official model tensor inventory establish the layer-0 K path. `inputs[1]` is RMS-normalized by `blk.0.attn_k_inp_norm.weight`; `build_lora_mm(layer.wk, inputs[1])` projects through `blk.0.attn_k.weight` before the K convolution. The matrix result is F32 `[1024,8]`. Convolution runs before reshape, clip, and the `Kcur-0` evaluation callback; the callback tensor shape is `[128,8,8]`.

The exact model tensor is Q5_K `[2304,1024]`, 1,622,016 bytes. Nine Q5_K blocks per row at 176 bytes each account for the complete payload size. The raw matrix output should be captured independently before convolution; validating only `Kcur-0` would mix projection and recurrent-convolution behavior.

## Evidence

- [Audit JSON](evidence/2026-12-07-p1-334-audit.json)
- [Audit script](../../scripts/audit_inkling_layer0_k_projection.py)
- Pinned upstream revision `171527522610996f5f0acf12334e185156ca8f44`; source SHA-256 `bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8`.
- Pinned model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`; tensor inventory SHA-256 `30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39`.
- `make audit-inkling-layer0-k-projection`, Ruff and `py_compile` pass.

## Boundary

This is a source and metadata audit. The raw K projection has not been captured or compared to the assembly API. There is no graph runtime, GPU or performance claim.

## Next task

P1.335 — capture the K-normalized input, raw Q5_K projection output and post-convolution callback from the pinned CPU run.
