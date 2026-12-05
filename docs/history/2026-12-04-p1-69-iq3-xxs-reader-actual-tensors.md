# P1.69 actual IQ3_XXS reader parity

- **Date:** 2026-12-04
- **Status:** complete for generic-reader decoding and hash parity; conversion/runtime support remains absent.
- **Input:** both type-18 tensors from the pinned IQ3_XXS artifact revision `f0da1097633dd7c2f5733e4077cff861be122245`, using the metadata and exact offsets recorded in P1.67.
- **Method:** streamed sequential immutable HTTP 206 ranges in 16,384-block chunks. Each chunk was read through `GGUF.read_f32`; generic-reader output was hashed and compared with P1.67's independent Python/C bitwise oracle output. Payloads were not persisted.
- **Result:** both tensors passed. Payload hashes and generic-reader F32 hashes match P1.67 exactly; total payload 520,224,768 bytes / 5,308,416 blocks. See [per-tensor result](evidence/2026-12-04-p1-69-iq3-xxs-reader-actual-tensors.json) and [range record](evidence/2026-12-04-p1-69-iq3-xxs-reader-actual-tensors.txt).
- **Regression:** 53 tests passed across existing conversion/reader coverage, IQ3_XXS standalone oracle, verifier, synthetic reader and actual-reader verifier tests. See [captured output](evidence/2026-12-04-p1-69-iq3-xxs-reader-regression.txt).
- **Limits:** no converter, `llm.asm` inference, adapter, semantic quality, throughput or GPU claim.

## Next atomic task

**P1.70 — implement a standalone source-backed IQ2_XXS decoder and compiled upstream oracle; do not integrate it into the reader or converter in that task.**
