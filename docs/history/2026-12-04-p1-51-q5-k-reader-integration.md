# P1.51 Q5_K reader integration

- **Date:** 2026-12-04
- **Status:** complete for generic GGUF tensor reads; converter and runtime architecture support remain gated.

Connected the verified Q5_K decoder to `GGUF.read_f32`. The path validates 256-element block alignment, 176-byte blocks, declared tensor length with GGUF alignment slack, and exact payload availability before decoding. The Qwen3-only converter architecture guard and its tensor mapping remain unchanged.

## Verification

- `python3 scripts/test_gguf_q5_k_reader.py` — 3 passed: high-bit plane, block scale path, alignment gap, malformed shapes/lengths.
- `python3 scripts/test_gguf_q5_k_oracle.py` — 3 passed, including compiled-C parity.
- `python3 scripts/test_verify_actual_q5_k_inventory.py` — 3 passed; all 29 actual tensors were validated in P1.49/P1.50.
- IQ4_NL, Q4_K, float, Q8 and inventory-contract regressions passed; `make docs-check` passed.

The feature matrix describes Q5_K as experimental reader-only decoding; this does not enable Inkling conversion or inference.

## Next task

**P1.52 — implement a standalone source-backed Q6_K decoder with compiled C transcription oracle and malformed-input tests.**
