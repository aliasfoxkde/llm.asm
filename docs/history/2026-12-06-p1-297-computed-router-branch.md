# P1.297 — carry computed router IDs through the FFN branch

## Result

Added an opt-in `--compute-topk` path to the branch harness. It applies the baseline C top-k operator to P1.231 biased F32 score rows, checks the resulting IDs against the pinned callback, and passes those computed ID arrays into indexed expert projection and weighted aggregation. The same IDs are checked against the P1.240 situ route records and the P1.231 route oracle before C aggregation proceeds.

The full computed controller/FFN branch validation passed for slots 11, 29, and 41: all 192 routes matched, controller/RMS/norm values and 55,296 FFN bridge values matched bytewise, and existing projection, aggregation, convolution, and replay checks passed. The prior P1.294 target was rerun without `--compute-topk`; its default capture-fed route path also passed, confirming the new mode is opt-in.

## Evidence

- [Computed-route validation](evidence/2026-12-06-p1-297-validation.json)
- [Updated default-path regression record](evidence/2026-12-06-p1-294-validation.json)
- [Branch harness](../../scripts/verify_inkling_ffn_branch_harness.py)
- [C top-k runtime adapter](../../scripts/inkling_topk_runtime.py)
- [Make target](../../Makefile)

## Boundary and next task

Router scores are still captured from the pinned upstream graph; this task computes only score-to-ID selection. It does not establish full Inkling generation, Qwen4 support, GPU execution, or performance. Next: P1.298 — audit how the router score rows can be derived from the current layer activation and catalog-bound router tensors, then choose a bounded connector.
