# P1.85 actual IQ2_S reader parity

- **Date:** 2026-12-04
- **Status:** complete for generic-reader output parity; converter/runtime support remains absent.
- **Input:** all six type-22 tensors in pinned artifact revision `f0da1097633dd7c2f5733e4077cff861be122245`, with exact offsets from P1.83.
- **Method:** fetched each immutable HTTP 206 range sequentially and decoded through `GGUF.read_f32` in 16,384-block chunks. Compared raw payload hashes and reader F32 hashes against P1.83 standalone Python/C evidence. Payloads were not persisted.
- **Result:** all six tensors passed; total payload 1,305,870,336 bytes / 15,925,248 blocks. Every payload and decoded-output hash matches P1.83. See [per-tensor result](evidence/2026-12-04-p1-85-iq2-s-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-85-iq2-s-reader-actual-tensors.txt).
- **Regression:** 81 GGUF decoder/reader tests and one strict-range/hash verifier test passed. See [captured output](evidence/2026-12-04-p1-85-iq2-s-reader-regression.txt).
- **Limits:** no converter, `llm.asm` inference, adapter/quality, performance or GPU support claim. Whole-artifact SHA256 remains pinned, not recomputed.

## Next atomic task

Resume the next unresolved Phase 1 checklist item; no Inkling converter/runtime inference claim follows from reader parity.
