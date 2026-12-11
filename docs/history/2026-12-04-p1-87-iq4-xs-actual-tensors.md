# P1.87 actual IQ4_XS tensor parity

- **Date:** 2026-12-04
- **Status:** complete for standalone decoder parity; generic-reader integration remains separate.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, size 10,608,205,952 bytes. Whole-artifact SHA256 is pinned, not recomputed.
- **Metadata:** exact GGUF header bytes 0–11,977,855 ended at data offset 11,977,856 and contained no tensor payload. It identifies 37 IQ4_XS tensors. Header-range SHA256: `7f05c23c2604e70ab30dc7ee9d86e1da0d8820454608043a72a07a4f8d1c008b`. See [inventory](evidence/2026-12-04-p1-87-iq4-xs-inventory.json).
- **Validation:** strict immutable HTTP 206 ranges streamed sequentially in 16,384-block chunks; all Python/C outputs matched bitwise across 116,563,968 bytes / 857,088 blocks. Payloads were not persisted. See [per-tensor hashes](evidence/2026-12-04-p1-87-iq4-xs-actual-tensors.json) and [range record](evidence/2026-12-04-p1-87-iq4-xs-actual-tensors.txt).
- **Regression:** 86 GGUF decoder/reader tests and 2 range/verifier tests passed. See [captured output](evidence/2026-12-04-p1-87-iq4-xs-regression.txt).
- **Limits:** no generic reader, converter, inference, adapter/quality, throughput or GPU claim.

## Next atomic task

**P1.88 — integrate IQ4_XS in `GGUF.read_f32` with synthetic shape/alignment/truncation tests; preserve converter architecture gates.**
