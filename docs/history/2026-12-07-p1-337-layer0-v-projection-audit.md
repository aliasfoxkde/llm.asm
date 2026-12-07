# P1.337 — Layer-0 V projection contract audit

## Result

Pinned source and inventory establish the exact layer-0 V path. Layer 0 is sliding-window attention. On the initial prompt graph with no loop messages, `inputs[2]` aliases `inputs[0]`, and both use the learned `blk.0.attn_norm.weight`. With loop messages, V receives its own controlled input but still uses the shared SWA norm. The full-attention-only `attn_v_inp_norm.weight` and `attn_v_conv_proj.weight` tensors are absent from layer 0.

`build_lora_mm(layer.wv, inputs[2])` reads Q5_K `blk.0.attn_v.weight` `[2304,1024]` and produces F32 `[1024,8]` before convolution. The SWA path supplies no convolution projection. It reshapes to `[128,8,8]`, applies RMSNorm, then calls back `Vcur-0`. This is distinct from K's post-convolution clipping path.

## Evidence

- [Audit JSON](evidence/2026-12-07-p1-337-audit.json)
- [Audit script](../../scripts/audit_inkling_layer0_v_projection.py)
- Pinned source revision `171527522610996f5f0acf12334e185156ca8f44`; source SHA-256 `bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8`.
- Pinned model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`; tensor inventory SHA-256 `30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39`.
- `make audit-inkling-layer0-v-projection` and Ruff passed.

## Boundary

This is a source and metadata audit. No V capture, Q5_K operator parity, graph runtime, GPU execution or performance claim is included.

P1.338 and P1.339 subsequently captured and validated this path; see the linked phase checklist and V reports.
