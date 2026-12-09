# P1.72 IQ2_XXS generic GGUF reader integration

- **Date:** 2026-12-04
- **Status:** complete for generic tensor decoding; converter/runtime support and actual reader parity are separate.
- **Change:** `GGUF.read_f32` dispatches GGML type 16 through the source-verified IQ2_XXS decoder. It validates element block shape, expected 66-byte block sizes with the existing sub-64-byte alignment gap, and truncated reads. The Qwen3-only converter architecture gate was not changed.
- **Focused tests:** decoded value/shape, alignment gap, invalid shape/length, and short-read behavior are covered.
- **Regression:** 64 tests passed across existing readers, decoders, conversion/export metadata, actual standalone-oracle validators and IQ2_XXS reader coverage. See [captured output](evidence/2026-12-04-p1-73-iq2-xxs-reader-regression.txt).
- **Limits:** no actual IQ2_XXS tensor passed through the generic reader in this task; no model conversion, inference, quality, throughput, adapter, or GPU claim.

## Next atomic task

**P1.73 — stream all six actual IQ2_XXS tensors through `GGUF.read_f32` and compare payload/output hashes to P1.71; retain hashes/metadata only.**
