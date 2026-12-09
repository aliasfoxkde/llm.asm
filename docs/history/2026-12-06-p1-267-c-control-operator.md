# P1.267 checked C loop-control operator

## Result

Added `inkling_control_apply`, a baseline-safe scalar C implementation of the pinned source-order equation `(cur - forget_gate * cur) + gain_gate * message`. It validates pointers and element count, rejects non-finite inputs and arithmetic overflow, computes into temporary storage to prevent partial output, and safely permits output/input aliasing.

The new test loads the hash-pinned P1.263 trace and compares all 36,864 outputs at state slots 29 and 41 bytewise. It also checks an independent ordered F32 formula, invalid count, NaN rejection, overflow rejection, output atomicity, in-place aliasing, and an object-code no-AVX audit.

## Evidence

- [Quality and validation](evidence/2026-12-06-p1-267-quality.txt)
- [C implementation](../../shared/inkling_control.c)
- [Public API](../../shared/inkling_control.h)
- [Model-backed test](../../scripts/test_inkling_control_c.py)
- [Pinned P1.263 source capture](evidence/2026-12-06-p1-263-multivisit.tsv.gz)

## Scope boundary

This operator covers the elementwise controller only. RMS normalization, learned norm weighting, GGUF tensor binding, physical-layer scheduling, full-model inference, GPU execution and performance remain unimplemented or gated. P1.268 adds the C RMS/weight operator.
