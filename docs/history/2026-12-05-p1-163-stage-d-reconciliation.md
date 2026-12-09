# P1.163 Stage-D operator evidence reconciliation

- **Date:** 2026-12-05
- **Result:** reconciled P1.150–P1.162 oracle evidence with runtime stages A–G and corrected the current interpretation of P1.149. P1.149 accurately recorded the then-missing fixtures; later scalar fixtures now cover controller/residual mixing, convolution/state, relative-bias attention/sink, routing/SITU, Q/K clipping, QKV gating, post-convolution and residual branches.
- **Remaining gap:** these are equation-level synthetic slices. They do not integrate actual model tensor projections, multi-head/multi-token layouts, model state, LoRA, or an Inkling graph. Stage D is therefore not complete under the P1.140 acceptance table; E/F/G remain unpassed. Stages A–C have metadata/reader evidence, not executable model integration.
- **Evidence:** [P1.140 runtime boundary with current stage map](../planning/2026-12-05-inkling-cpu-runtime-boundary.md#evidence-status-update--2026-12-05); source-task evidence is linked there and in Phase 1 tasks.
- **Next:** P1.164 — connect the existing Q5_K decoder to one bounded actual `output.weight` row and a deterministic activation dot product, cross-checked by C. This tests one real stored tensor without claiming graph or model execution.
