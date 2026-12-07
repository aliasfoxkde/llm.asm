# P1.334 — Layer-0 K projection contract audit

## Result

Pinned upstream source and the official model tensor inventory establish the layer-0 K path. Layer 0 is sliding-window attention. For the initial prompt graph with no loop messages, K aliases the shared Q input after RMSNorm with `blk.0.attn_norm.weight`; with loop messages, K gets a distinct controlled input but still uses that shared norm. Only non-SWA layers use `blk.0.attn_k_inp_norm.weight`. The source expression projects `inputs[1]` through `blk.0.attn_k.weight` before K convolution. The matrix result is F32 `[1024,8]`. Convolution runs before reshape, clip, and the `Kcur-0` evaluation callback; the callback tensor shape is `[128,8,8]`.

The exact model tensor is Q5_K `[2304,1024]`, 1,622,016 bytes. Nine Q5_K blocks per row at 176 bytes each account for the complete payload size. The raw matrix output should be captured independently before convolution; validating only `Kcur-0` would mix projection and recurrent-convolution behavior. The original P1.334 record assumed the non-SWA normalization branch applied to layer 0. The P1.335 runtime capture showed that assumption was incorrect; this report and audit JSON supersede that interpretation.

## Evidence

- [Audit JSON](evidence/2026-12-07-p1-334-audit.json)
- [Audit script](../../scripts/audit_inkling_layer0_k_projection.py)
- [Corrected runtime capture validation](evidence/2026-12-07-p1-335-validation.json)
- Pinned upstream revision `171527522610996f5f0acf12334e185156ca8f44`; source SHA-256 `bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8`.
- Pinned model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`; tensor inventory SHA-256 `30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39`.
- `make audit-inkling-layer0-k-projection`, Ruff and `py_compile` pass.

## Boundary

This is a source and metadata audit. The raw K projection has not been captured or compared to the assembly API. There is no graph runtime, GPU or performance claim.

P1.335 and P1.336 subsequently captured and validated this path; their fixture and parity evidence are linked in the phase checklist.
