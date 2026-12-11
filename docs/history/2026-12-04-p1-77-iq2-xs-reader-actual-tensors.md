# P1.77 actual IQ2_XS reader parity

- **Date:** 2026-12-04
- **Status:** complete for generic-reader decoding and hash parity; conversion/runtime support remains absent.
- **Input:** all six type-17 tensors in the pinned artifact revision `f0da1097633dd7c2f5733e4077cff861be122245`, at offsets from the exact-header P1.75 inventory.
- **Method:** fetched exact immutable HTTP 206 ranges sequentially, decoded through `GGUF.read_f32` in 16,384-block chunks, and compared payload/output hashes against P1.75. Payloads were not persisted.
- **Result:** all six passed. Total: 1,178,468,352 bytes / 15,925,248 blocks. Every payload and generic-reader F32 hash matched P1.75. See [per-tensor result](evidence/2026-12-04-p1-77-iq2-xs-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-77-iq2-xs-reader-actual-tensors.txt).
- **Regression:** 75 tests passed across existing GGUF conversion/reader paths and IQ3/IQ2 quant decoder and verifier checks. See [captured output](evidence/2026-12-04-p1-77-iq2-xs-reader-regression.txt).
- **Limits:** no conversion, `llm.asm` inference, adapter behavior, quality, throughput, or GPU work.

## Next atomic task

**P1.78 — implement a standalone source-backed IQ1_S decoder and compiled upstream oracle; do not add generic-reader or converter dispatch in that task.**
