# P1.64 IQ3_S generic GGUF reader integration

- **Date:** 2026-12-04
- **Status:** complete for generic tensor decoding; converter architecture remains unchanged and Inkling runtime is unsupported.
- **Change:** `GGUF.read_f32` recognizes GGML type 21, validates divisibility by 256, checks declared byte size with the existing <64-byte GGUF alignment-gap allowance, rejects short reads, and dispatches to the source-verified IQ3_S decoder. The Qwen3-only architecture assertion in the converter remains unchanged.
- **Focused tests:** `scripts/test_gguf_iq3_s_reader.py` covers decoded values including the ninth codebook-index bit/sign/scale, output shape, allowed alignment gap, malformed shape/declared length, and truncated payload.
- **Regression:** 39 tests passed across F32/F16/BF16 and Q8_0 reads/oracles/repack, IQ4_NL/Q4_K/Q5_K/Q6_K readers, IQ3_S decoder/oracle/actual-range verifier, tensor conversion manifest, and asmbin export metadata. See [raw test output](evidence/2026-12-04-p1-64-iq3-s-reader-regression.txt).
- **Limits:** no actual IQ3_S tensor was read through this generic-reader integration yet; P1.65 performs that separate bounded parity check. No Inkling conversion, inference, quality, benchmark or GPU operation was performed.

## Next atomic task

**P1.65 — stream all four actual IQ3_S tensors through `GGUF.read_f32` in bounded chunks and compare each output hash with P1.63's direct decoder evidence; retain hashes/metadata only.**
