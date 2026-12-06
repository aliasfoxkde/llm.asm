# P1.255 — Weighted MoE aggregation seam audit

The post-down path has two distinct layouts and operations. The IQ4_NL indexed
dispatcher scatters route outputs to token-major, selection-major slots. The
pinned Inkling graph multiplies each route output by its normalized router
weight, then creates views in ascending top-k selection position (0 through 7) and
performs successive F32 additions. These positions are ranked by descending
biased score; they are not sorted by numeric expert ID. The resulting `[token, embedding]` tensor is the
current input to the FFN recurrent convolution.

P1.234 validates post-projection weighting and the scale-8 applied router
weights. P1.237 validates the ascending-selection-position reduction bitwise against an
independent sequential F32 reference and bridges the aggregate to the captured
convolution input bitwise. P1.238 validates the subsequent checked C
convolution transition. The in-tree `inkling_moe_dispatch` API currently only
builds route groups and scatters outputs; it does not apply router weights or
perform weighted reduction. The dispatcher's route scatter preserves token/selection positions, which can feed the reduction without sorting by expert ID.

**Met. Next:** P1.256 — implement a baseline-safe checked C weighted-expert
aggregation API that accepts token/selection-major route outputs and IDs,
applies selected normalized weights in F32, reduces in ascending expert order,
and matches the captured layer-11 aggregate before the existing convolution
API is invoked. No loader or graph runtime claim.

**Evidence:** [P1.234 weighting validation](2026-12-06-p1-234-moe-weighted-output.md),
[P1.237 ordered aggregate validation](2026-12-06-p1-237-moe-aggregate-validation.md),
[P1.238 convolution composition](2026-12-06-p1-238-ffn-convolution-composition.md),
[dispatch implementation](../../shared/inkling_moe_dispatch.c), and
[dispatch API](../../shared/inkling_moe_dispatch.h).
