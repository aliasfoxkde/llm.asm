# P1.89 actual IQ4_XS reader parity

- **Date:** 2026-12-04
- **Status:** complete for generic-reader output parity; converter/runtime support remains absent.
- **Input:** all 37 type-23 tensors in pinned artifact revision `f0da1097633dd7c2f5733e4077cff861be122245`, using exact offsets from P1.87.
- **Method:** streamed each strict immutable HTTP 206 range sequentially through `GGUF.read_f32` in 16,384-block chunks and compared raw and decoded-F32 hashes with P1.87. Payloads were not persisted.
- **Result:** 37 tensors passed, covering 116,563,968 bytes / 857,088 blocks. Every payload and reader output hash matches P1.87. See [per-tensor results](evidence/2026-12-04-p1-89-iq4-xs-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-89-iq4-xs-reader-actual-tensors.txt).
- **Regression:** 89 GGUF decoder/reader tests and one range/hash verifier test passed. See [captured output](evidence/2026-12-04-p1-89-iq4-xs-reader-regression.txt).
- **Limits:** no converter, `llm.asm` inference, adapter/quality, performance or GPU claim. Whole-artifact SHA256 remains pinned, not recomputed.

## Next atomic task

**P1.90 — reconcile all 704 pinned tensor types against decoder and reader evidence; document remaining converter/runtime blockers and the next prerequisite without weakening the architecture gate.**
