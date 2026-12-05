# P1.84 IQ2_S generic reader integration

- **Date:** 2026-12-04
- **Status:** complete for synthetic reader dispatch and input validation; actual tensor reader parity remains P1.85.
- **Change:** `GGUF.read_f32` dispatches type 22 to the standalone IQ2_S decoder. It checks element count divisible by 256, exact expected block bytes with the existing alignment allowance, and short payload reads.
- **Converter boundary:** the Qwen3-only converter architecture guard was not changed.
- **Validation:** 81 GGUF decoder/reader tests and 5 Inkling runtime schema tests pass; includes three new IQ2_S reader cases for dispatch, alignment gap and invalid/truncated data. See [captured tests](evidence/2026-12-04-p1-84-iq2-s-reader-tests.txt).
- **Limits:** actual tensors are validated through the standalone decoder only; no converter, inference, adapter/quality, performance or GPU claim.

## Next atomic task

**P1.85 — validate all six pinned IQ2_S tensors through `GGUF.read_f32`, requiring payload and decoded-output hashes to match P1.83.**
