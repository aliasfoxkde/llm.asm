# P1.96 IQ1_S reader parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader hash parity.
- **Input:** all three type-19 tensors in the pinned IQ3_S GGUF; exact ranges from P1.95.
- **Method:** streamed immutable HTTP 206 ranges sequentially through `GGUF.read_f32` in 16,384-block chunks and compared payload/output hashes with P1.95. Payloads were not persisted.
- **Result:** all three tensors / 398,131,200 bytes / 7,962,624 blocks passed; both hash sets match P1.95. See [per-tensor result](evidence/2026-12-04-p1-96-iq1-s-iq3s-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-96-iq1-s-iq3s-reader-actual-tensors.txt).
- **Regression:** 89 GGUF tests and one hash/range verifier test passed. See [captured output](evidence/2026-12-04-p1-96-iq1-s-iq3s-reader-regression.txt).
- **Limits:** no converter, inference, adapter/quality, performance or GPU claim. Whole-file SHA256 remains pinned, not recomputed.

## Next atomic task

**P1.97 — validate the three IQ2_S tensors in the IQ3_S artifact variant against standalone Python/C decoding.**
