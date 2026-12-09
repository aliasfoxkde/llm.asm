# P1.340 — Layer-0 relative-position projection audit

Pinned upstream source (`171527522610996f5f0acf12334e185156ca8f44`) and the model inventory establish the first-pass layer-0 contract. The input is the shared normalized F32 `[2304,8]` attention state; `blk.0.attn_rel.weight` is BF16 `[2304,384]` and produces F32 `[384,8]`. The result is reshaped to `[16,24,8]`, clipped using `blk.0.attn_rel_clip.weight` and threshold 8, then exposed as `Rcur-0`. The non-SWA tau multiplication is skipped. The relative-bias table is separately catalogued and is not part of this projection.

**Evidence:** [audit JSON](evidence/2026-12-07-p1-340-audit.json), [audit script](../../scripts/audit_inkling_layer0_relative_projection.py), and [Make target](../../Makefile).

**Boundary:** source, graph ancestry and tensor inventory audit only. No capture, projection arithmetic, full runtime, GPU or performance claim. P1.341 captures the input, raw BF16 projection and `Rcur-0` callback.
