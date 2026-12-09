# P1.424 — Layer-4 relative-logit inputs

**Date:** 2026-12-07. **Result:** capture and source-ordered clipping/table/sink validation passed.

## Capture and lineage

Captured a fixed eight-token prompt at positions 0–7, visit 0, state slot 0, through the CPU graph. Q/R/sink projections share the normalized Q input, which matches the P1.418 bridge. The raw Q projection output matches the P1.420 project-validated Q output bitwise. Pinned upstream model source and P1.418/P1.420 trace identities are checked by the verifier.

Active layer-4 payload metadata:

| Tensor | GGML type | Shape | Bytes |
|---|---|---:|---:|
| Q | IQ4_XS (23) | `[2304,3072]` | 3,760,128 |
| R | BF16 (30) | `[2304,384]` | 1,769,472 |
| Sink projection | BF16 (30) | `[2304,24]` | 110,592 |
| Relative bias | F32 (0) | `[16,1024]` | 65,536 |

## Results

- Q clipping reference max absolute error: `0`.
- R clipping reference max absolute error: `9.5367431640625e-7`.
- Relative table: all 196,800 F32 dot outputs match exactly.
- Table minus learned sink: exact across all outputs.
- Command: `make test-inkling-layer4-relative-logits`; the archived gzip trace was independently revalidated and yields byte-identical JSON.

## Open projection work and limits

Q has project-owned IQ4_XS projection parity from P1.420. R and sink raw BF16 projection values in this trace are upstream outputs; they are not yet independently passed through a project-owned BF16 matmul using the mapped active payloads. P1.425 covers that gap. This task reaches inputs to fused attention only; it does not validate fused attention, cache mutation, generation, GPU execution, full model runtime or performance.

Evidence: [validation](evidence/2026-12-07-p1-424-validation.json), [capture](evidence/2026-12-07-p1-424-relative-logits.tsv.gz), [T5500 state](evidence/2026-12-07-p1-424-t5500-state.txt), [pinned model source](evidence/2026-12-07-p1-422-pinned-inkling2.cpp), [capture implementation](../../scripts/reference/inkling_layer4_relative_logits_capture.cpp), and [verifier](../../scripts/verify_inkling_layer4_relative_logits.py).
