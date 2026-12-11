# P1.73 actual IQ2_XXS reader parity

- **Date:** 2026-12-04
- **Status:** complete for generic-reader decoding and hash parity; converter/runtime support remains absent.
- **Input:** six IQ2_XXS tensors from the pinned artifact revision `f0da1097633dd7c2f5733e4077cff861be122245`, with offsets established by the exact header-only P1.71 inventory.
- **Method:** fetched each exact payload range sequentially with HTTP 206 and decoded in 16,384-block chunks through `GGUF.read_f32`. Compared payload hashes and reader output hashes against P1.71's standalone Python/C bitwise oracle evidence. No tensor payloads were persisted.
- **Result:** all six tensors passed. Total payload: 1,051,066,368 bytes / 15,925,248 blocks. Every payload and decoded-F32 hash matches P1.71. See [per-tensor evidence](evidence/2026-12-04-p1-73-iq2-xxs-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-73-iq2-xxs-reader-actual-tensors.txt).
- **Regression:** 64 tests passed across generic readers, quant decoders, conversion/export metadata and IQ2_XXS streaming/reader validation. See [captured output](evidence/2026-12-04-p1-73-iq2-xxs-reader-regression.txt).
- **Limits:** no converter, `llm.asm` inference, adapter, semantic quality, throughput or GPU claim.

## Next atomic task

**P1.74 — implement a standalone source-backed IQ2_XS decoder and compiled upstream oracle; keep it out of reader/converter/runtime dispatch until that task passes.**
