# P1.43 IQ4_NL reader integration

- **Date:** 2026-12-04
- **Status:** complete for generic tensor-reader decoding; architecture and full conversion remain gated.

Connected the verified standalone IQ4_NL decoder to GGUF.read_f32 in scripts/gguf_q2_to_asmbin.py. The reader validates 32-element alignment, declared byte size (allowing the existing GGUF alignment gap), exact payload availability, and then returns shaped float32 values. The command-line converter's Qwen3-only architecture check and conversion mapping were not changed. This is reader capability only; it does not enable Inkling conversion.

## Verification

- python3 scripts/test_gguf_iq4_nl_reader.py — 3 passed: lookup order, scale/alignment handling, malformed shape/length failures.
- python3 scripts/test_gguf_iq4_nl_oracle.py — 3 passed.
- python3 scripts/test_gguf_float_read.py — 6 passed.
- python3 scripts/test_q8_0_upstream_oracle.py — 1 passed.
- python3 scripts/test_verify_actual_iq4_nl_inventory.py — 3 passed; all 21 actual model tensors were validated in P1.41/P1.42.
- python3 scripts/test_inkling_execution_contract.py — 8 passed.
- make docs-check and git diff --check — passed.

The feature matrix describes IQ4_NL as experimental reader-only support. Ten other source quant formats remain without decoders; model architecture, tokenizer/template, adapter, graph and inference requirements remain unsatisfied.

## Next task

**P1.44 — implement a source-backed Q4_K block decoder with a compiled C transcription oracle and deterministic malformed-input tests.** Do not integrate full-model conversion or inference.
