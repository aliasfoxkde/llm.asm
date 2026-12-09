# P1.65 actual IQ3_S tensor parity through the generic reader

- **Date:** 2026-12-04
- **Status:** complete for reader decoding and hash parity; converter/runtime support remains absent.
- **Input:** immutable `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` revision `f0da1097633dd7c2f5733e4077cff861be122245`, IQ3_S artifact. The artifact SHA is pinned from the manifest and was not recomputed in this ranged read.
- **Method:** fetched each of the four tensor payloads sequentially using bounded HTTP byte ranges, then decoded each 16,384-block chunk with the generic `GGUF.read_f32` path. Payloads were not persisted.
- **Result:** all four payload SHA256 values equal P1.63; all four generic-reader F32 SHA256 values equal P1.63's compiled-C-oracle-verified outputs. Total payload: 1,167,851,520 bytes; 10,616,832 blocks.
- **Regression:** 41 tests passed for float/Q8 readers, Q8 repack, IQ4_NL/Q4_K/Q5_K/Q6_K/IQ3_S readers and oracles, actual-tensor verifier contracts, conversion manifest, and asmbin metadata. See [captured output](evidence/2026-12-04-p1-65-iq3-s-reader-regression.txt).
- **Machine evidence:** [per-tensor hashes and metadata](evidence/2026-12-04-p1-65-iq3-s-reader-actual-tensors.json), [range run log](evidence/2026-12-04-p1-65-iq3-s-reader-actual-tensors.txt).
- **Limits:** this proves the generic Python reader's IQ3_S decoding on all tensors in the pinned artifact. It does not test conversion, `llm.asm` inference, adapter behavior, quality, throughput, or GPU execution.

## Next atomic task

**P1.66 — implement a source-backed standalone IQ3_XXS block decoder and compiled upstream oracle.** Acceptance must include exact pinned source/layout evidence and deterministic Python/C bitwise tests. Do not claim GGUF-reader, converter, or runtime support in this task.
