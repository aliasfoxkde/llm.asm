# P1.98 IQ2_S reader parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader hash parity.
- **Input:** all three type-22 tensors from the official IQ3_S GGUF, exact offsets from P1.97.
- **Method:** strict immutable HTTP 206 ranges streamed sequentially through `GGUF.read_f32` in 16,384-block chunks; compared payload and decoded-F32 hashes to P1.97. Payloads were not persisted.
- **Result:** all three tensors / 652,935,168 bytes / 7,962,624 blocks passed; input and output hashes match P1.97. See [per-tensor results](evidence/2026-12-04-p1-98-iq2-s-iq3s-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-98-iq2-s-iq3s-reader-actual-tensors.txt).
- **Regression:** 89 GGUF tests and one range/hash verifier test passed. See [captured output](evidence/2026-12-04-p1-98-iq2-s-iq3s-reader-regression.txt).
- **Limits:** no converter, inference, adapter/quality, performance or GPU claim; whole-file SHA remains pinned, not recomputed.

## Next atomic task

**P1.99 — validate all six IQ3_XXS tensors in the IQ3_S artifact variant against the standalone Python/C oracle.**
