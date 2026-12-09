# P1.94 IQ2_XS reader parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader hash parity.
- **Input:** both type-17 tensors in the official IQ3_S GGUF, using exact offsets from P1.93.
- **Method:** streamed strict immutable HTTP 206 ranges sequentially through `GGUF.read_f32` in 16,384-block chunks and compared payload/output hashes with P1.93. Payloads were not persisted.
- **Result:** both tensors / 392,822,784 bytes / 5,308,416 blocks passed; both hash sets match P1.93. See [per-tensor results](evidence/2026-12-04-p1-94-iq2-xs-iq3s-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-94-iq2-xs-iq3s-reader-actual-tensors.txt).
- **Regression:** 89 GGUF tests and one range/hash verifier test passed. See [captured output](evidence/2026-12-04-p1-94-iq2-xs-iq3s-reader-regression.txt).
- **Limits:** no converter, inference, adapter/quality, performance or GPU claim. Whole-file SHA256 remains pinned, not recomputed.

## Next atomic task

**P1.95 — validate all three IQ1_S tensors in the IQ3_S artifact variant against the standalone Python/C decoder.**
