# P1.80 IQ1_S generic GGUF reader integration

- **Date:** 2026-12-04
- **Status:** complete for generic tensor decoding; converter/runtime support and actual reader parity remain separate.
- **Change:** `GGUF.read_f32` recognizes GGML type 19 and dispatches through the source-verified IQ1_S decoder. It validates block shape, expected 50-byte block length with the existing less-than-64-byte alignment gap, and short reads. The Qwen3-only converter architecture guard remains unchanged.
- **Focused tests:** decoded values/shape, alignment gap, malformed shape/length and truncated payload.
- **Regression:** 86 tests passed across existing GGUF conversion/readers and IQ1_S/IQ2/IQ3 decoder/verifier coverage. See [captured output](evidence/2026-12-04-p1-81-iq1-s-reader-regression.txt).
- **Limits:** only synthetic reader fixtures were used. No conversion, model inference, adapter, quality, throughput, or GPU claim.

## Next atomic task

**P1.81 — stream all three actual IQ1_S tensors through `GGUF.read_f32` and compare payload/output hashes with P1.79.**
