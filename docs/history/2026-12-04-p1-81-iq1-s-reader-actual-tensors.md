# P1.81 actual IQ1_S reader parity

- **Date:** 2026-12-04
- **Status:** complete for generic-reader decoding and hash parity; converter/runtime support remains absent.
- **Input:** all three type-19 tensors in the pinned artifact revision `f0da1097633dd7c2f5733e4077cff861be122245`, using exact offsets from P1.79's header inventory.
- **Method:** fetched each immutable HTTP 206 range sequentially and decoded in 16,384-block chunks through `GGUF.read_f32`; compared payload and F32 hashes against P1.79's standalone Python/C oracle evidence. Payloads were not persisted.
- **Result:** all three tensors passed. Total payload: 398,131,200 bytes / 7,962,624 blocks. All generic-reader output and payload hashes match P1.79. See [per-tensor result](evidence/2026-12-04-p1-81-iq1-s-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-81-iq1-s-reader-actual-tensors.txt).
- **Regression:** 86 tests passed across existing GGUF readers/conversion metadata and quant decoder/oracle/verifier suites. See [captured output](evidence/2026-12-04-p1-81-iq1-s-reader-regression.txt).
- **Limits:** no converter, `llm.asm` inference, adapter quality, throughput, or GPU work.

## Next atomic task

**P1.82 — implement a standalone source-backed IQ2_S decoder and compiled upstream oracle; do not add generic-reader or converter dispatch in that task.**
