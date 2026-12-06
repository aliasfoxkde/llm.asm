# P1.268 checked C RMS and learned norm-weight operators

## Result

Added `inkling_rms_norm_apply` and `inkling_norm_weight_apply`. RMS normalization follows the pinned ggml CPU source sequence: F32 square, `ggml_float` accumulation, F32 mean and scale, then F32 element scaling. Learned weights are applied as a separate source-ordered F32 multiply. Both APIs validate dimensions and finite inputs, reject arithmetic overflow, compute into temporary buffers, and leave outputs unchanged on failure. Input/output aliasing is supported.

The test runs the C controller from actual P1.263 operands, feeds its computed output to C RMS, and feeds the computed RMS values into C learned weighting. All 36,864 RMS and weighted outputs at slots 29/41 match the P1.225/P1.226 captures byte-for-byte. Invalid shape and epsilon, NaN, square and weighting overflow, failure atomicity, in-place aliases and a no-AVX object audit pass.

## Evidence

- [Quality and validation](evidence/2026-12-06-p1-268-quality.txt)
- [C implementation](../../shared/inkling_norm.c)
- [Public API](../../shared/inkling_norm.h)
- [Model-backed test](../../scripts/test_inkling_norm_c.py)
- [Pinned traces](evidence/2026-12-06-p1-263-multivisit.tsv.gz)

## Scope boundary

This connects captured controller operands through normalization; it does not implement model tensor loading, attention, a full layer scheduler, generation, GPU execution or performance measurement. P1.269 composes this C input path into the existing C FFN branch.
