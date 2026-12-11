# P1.83 actual IQ2_S tensor parity

- **Date:** 2026-12-04
- **Status:** complete for standalone decoder parity; generic-reader integration remains separate.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, size 10,608,205,952 bytes. Whole-artifact SHA256 remains pinned, not recomputed.
- **Metadata:** exact GGUF header bytes 0–11,977,855 ended at data offset 11,977,856 and contained no tensor payload. It identifies six IQ2_S tensors of 217,645,056 bytes each. Header-range SHA256 is `7f05c23c2604e70ab30dc7ee9d86e1da0d8820454608043a72a07a4f8d1c008b`. See [inventory](evidence/2026-12-04-p1-83-iq2-s-inventory.json).
- **Validation:** each tensor was fetched as a strict HTTP 206 immutable range and streamed sequentially in 16,384-block chunks. Python and compiled C oracle outputs matched bitwise across 1,305,870,336 bytes / 15,925,248 blocks. Only hashes and metadata were retained; no payload was persisted. See [per-tensor hashes](evidence/2026-12-04-p1-83-iq2-s-actual-tensors.json) and [range record](evidence/2026-12-04-p1-83-iq2-s-actual-tensors.txt).
- **Regression:** 78 GGUF decoder/reader tests and 2 verifier tests passed. See [captured output](evidence/2026-12-04-p1-83-iq2-s-regression.txt).
- **Limits:** no generic reader, converter, `llm.asm` inference, adapter/quality, performance or GPU claim. The installed `gguf` package requires tensor-instantiation bypass because it rejects unrelated GGML type ID 42.

## Next atomic task

**P1.84 — integrate IQ2_S type 22 in `GGUF.read_f32` with synthetic shape/alignment/truncation tests; preserve converter architecture gates.**
