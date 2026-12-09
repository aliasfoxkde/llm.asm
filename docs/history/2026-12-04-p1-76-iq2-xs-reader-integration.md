# P1.76 IQ2_XS generic GGUF reader integration

- **Date:** 2026-12-04
- **Status:** complete for generic tensor decoding; conversion/runtime and actual reader parity are separate.
- **Change:** `GGUF.read_f32` dispatches GGML type 17 to the source-verified IQ2_XS decoder. Shape, 74-byte block length, allowed sub-64-byte alignment padding and truncated reads are checked. The Qwen3-only converter architecture gate is unchanged.
- **Focused tests:** decoded fixture values/shape, alignment gap, malformed shape/length, and truncated payload.
- **Regression:** 75 tests passed across existing reader/conversion/decoder coverage and IQ2_XS actual-oracle/reader checks. See [captured output](evidence/2026-12-04-p1-77-iq2-xs-reader-regression.txt).
- **Limits:** this task used synthetic reader fixtures only. It does not claim conversion, model inference, quality, throughput, adapter, or GPU behavior.

## Next atomic task

**P1.77 — stream all six actual IQ2_XS tensors through `GGUF.read_f32` in bounded chunks and compare hashes with P1.75.**
