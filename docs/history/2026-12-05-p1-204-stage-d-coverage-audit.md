# P1.204 — Stage D coverage audit and next capture selection

- **Date:** 2026-12-05
- **Result:** complete; updated the runtime boundary gap table with model-backed projection and four-role convolution results, while preserving Stage D as gated.
- **Coverage:** quantized projection uses and expert routes have real model evidence (P1.173–P1.185); all convolution roles now have multi-token, multi-pass, shared-state capture evidence (P1.192–P1.203). Controller/residual, relative-bias attention/sink/softmax, Q/K clipping/QKV gate, and composed MoE/SITU remain synthetic or disconnected from model intermediates.
- **Next slice:** layer-11 `Qcur` after optional per-channel scaling, rowwise L2 clipping, and full-attention `tau`, across all three core passes. The Q5_K projection/activation is already captured and validated at the final prompt token by P1.174; the Q clip is F32 `[128,24]`; upstream callback naming exposes `Qcur-11`.
- **Evidence:** [capture audit](../research/2026-12-05-stage-d-next-capture-audit.md), [updated runtime boundary plan](../planning/2026-12-05-inkling-cpu-runtime-boundary.md), [P1.174 projection evidence](evidence/2026-12-05-p1-174-all-q5-projections.json), and [source-backed convolution history](2026-12-05-p1-203-cross-pass-convolution-state.md).
- **Boundary:** audit and task selection only. No implementation, model generation, performance measurement, GPU workload, or Stage D/E support claim.
- **Next:** P1.205, model-backed Q clipping/tau validation for all layer-11 core passes.
