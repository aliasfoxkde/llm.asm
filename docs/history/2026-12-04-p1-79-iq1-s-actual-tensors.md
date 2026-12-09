# P1.79 actual IQ1_S tensor parity

- **Date:** 2026-12-04
- **Status:** complete for all type-19 tensors in the pinned artifact; generic-reader integration remains separate.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, size 10,608,205,952 bytes. Whole-artifact SHA256 is pinned from the manifest and was not recomputed.
- **Metadata:** exact bytes `0–11,977,855` of the GGUF v3 header ended at data offset `11,977,856` and contained no tensor payload. The 704-record table identifies three IQ1_S tensors; header-range SHA256 is `7f05c23c2604e70ab30dc7ee9d86e1da0d8820454608043a72a07a4f8d1c008b`. See [inventory evidence](evidence/2026-12-04-p1-79-iq1-s-inventory.json).
- **Validation:** all three exact tensor ranges were streamed sequentially through standalone Python and compiled C decoder paths in 16,384-block chunks. Output matched bitwise across 398,131,200 bytes / 7,962,624 blocks. Only hashes and metadata were retained. See [per-tensor manifest](evidence/2026-12-04-p1-79-iq1-s-actual-tensors.json) and [range record](evidence/2026-12-04-p1-79-iq1-s-actual-tensors.txt).
- **Regression:** 82 tests passed across existing GGUF readers/decoders/conversion metadata and IQ1_S/IQ2/IQ3 oracle/verifier suites. See [captured output](evidence/2026-12-04-p1-79-iq1-s-regression.txt).
- **Parser note:** Python `gguf` 0.19.0 rejects unrelated type ID 42 during payload view construction; tensor instantiation was bypassed to read header records. The exact range stopped at the data offset.
- **Limits:** no generic reader, converter, model inference, adapter, semantic quality, throughput or GPU work.

## Next atomic task

**P1.80 — integrate type 19 in `GGUF.read_f32` with synthetic shape/alignment/truncation tests; preserve the Qwen3-only converter architecture gate.**
