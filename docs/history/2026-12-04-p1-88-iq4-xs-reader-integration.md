# P1.88 IQ4_XS generic reader integration

- **Date:** 2026-12-04
- **Status:** complete for synthetic dispatch and byte-validation; actual reader parity is P1.89.
- **Change:** `GGUF.read_f32` dispatches type 23 to the standalone IQ4_XS decoder, with element-count, expected byte-length, alignment and truncation guards.
- **Converter boundary:** the Qwen3-only architecture gate is unchanged.
- **Validation:** 89 GGUF tests and 5 Inkling runtime schema tests pass. The GGUF suite includes three IQ4_XS reader tests. See [captured output](evidence/2026-12-04-p1-88-iq4-xs-reader-tests.txt).
- **Limits:** no actual tensor range through reader, converter, inference, adapter/quality, performance or GPU claim.

## Next atomic task

**P1.89 — validate all 37 actual type-23 tensors through `GGUF.read_f32`, requiring payload and decoded-output hashes to match P1.87.**
