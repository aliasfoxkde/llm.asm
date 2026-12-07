# P1.356 — Runtime-dispatched BF16 variable batches

Added a generic `inkling_bf16_project_batch` API. Existing scalar and SSE2 APIs keep their explicit behavior. The generic API checks both runtime AVX2/OS support and whether the staged candidate is linked; it uses staged AVX2 for each full eight-token group when available and keeps SSE2 batch8/batch4/single handling for unavailable paths and remainders.

The pinned 2,304-input, 384-row projection passes counts 1–17 on Ryzen 7 5700U with the AVX2 candidate linked and with the baseline-only library where the weak candidate symbol is absent. Both cases preserve output guards and reject zero tokens and mismatched activation widths without writes. Across 5 warmups and 31 alternating paired measurements per count, the generic API is 1.349× faster than explicit SSE2 at eight tokens, 1.349× at sixteen, and 1.316× at seventeen. Counts 1–7 range from 0.998× to 1.000×, within measurement noise.

On the T5500 Xeon X5675, runtime AVX2 is unavailable and the generic API uses SSE2. Counts 1–17 pass at maximum upstream error `1.90735e-6`; the eight-token timing is 1.000× explicit SSE2. No GPU work was run; GPU0 stayed at 14,855 MiB/0% and GPU1 stayed empty/0%.

## Evidence

- Ryzen with staged candidate linked: [validation](evidence/2026-12-07-p1-356-local-validation.json)
- Ryzen baseline library without AVX2 candidate: [validation](evidence/2026-12-07-p1-356-local-baseline-validation.json)
- X5675 dispatch validation: [validation](evidence/2026-12-07-p1-356-t5500-validation.json)
- Ryzen paired benchmark: [manifest](evidence/2026-12-07-p1-356-local.json), [raw samples](evidence/2026-12-07-p1-356-local-raw.tsv)
- X5675 paired benchmark: [manifest](evidence/2026-12-07-p1-356-t5500.json), [raw samples](evidence/2026-12-07-p1-356-t5500-raw.tsv)

**Limit:** this is an operator-level API not yet called from the complete model graph. The measured AVX2 implementation still uses target-attributed C intrinsics; P1.357 ports the proven kernel to NASM before model-runtime adoption.
