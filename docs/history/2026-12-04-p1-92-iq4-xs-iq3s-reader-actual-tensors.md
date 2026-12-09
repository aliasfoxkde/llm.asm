# P1.92 IQ4_XS reader parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader hash parity.
- **Input:** all ten type-23 tensors in `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, exact offsets from P1.91.
- **Method:** streamed strict immutable HTTP 206 ranges sequentially through `GGUF.read_f32` in 16,384-block chunks; compared payload and decoded-F32 hashes with P1.91. Payloads were not persisted.
- **Result:** all ten tensors / 30,081,024 bytes / 221,184 blocks passed; both hash sets match P1.91. See [per-tensor result](evidence/2026-12-04-p1-92-iq4-xs-iq3s-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-92-iq4-xs-iq3s-reader-actual-tensors.txt).
- **Regression:** 89 GGUF decoder/reader tests and one range/hash verifier test passed. See [captured output](evidence/2026-12-04-p1-92-iq4-xs-iq3s-reader-regression.txt).
- **Limits:** no converter, inference, adapter/quality, performance or GPU claim. Whole-file hash remains pinned, not recomputed.

## Next atomic task

**P1.93 — validate the two IQ2_XS tensors in the IQ3_S artifact variant using pinned standalone Python/C decoder parity.**
