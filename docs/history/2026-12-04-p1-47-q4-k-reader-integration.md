# P1.47 Q4_K reader integration

- **Date:** 2026-12-04
- **Status:** complete for generic GGUF tensor reads; full conversion and inference remain unsupported.

Connected the verified Q4_K decoder to `GGUF.read_f32`. The branch checks element divisibility by 256, expected 144-byte blocks, declared tensor length (including existing GGUF alignment slack), and short reads before decoding to float32. The Qwen3-only converter architecture selection and tensor-name mapping remain unchanged.

## Verification

- `python3 scripts/test_gguf_q4_k_reader.py` — 3 passed: grouped scale/minimum mapping, alignment slack, malformed shapes and lengths.
- `python3 scripts/test_gguf_q4_k_oracle.py` — 3 passed, including bitwise compiled-C parity.
- Existing Q4_K actual tensor verifier passed for all 22 tensors in P1.45/P1.46.
- Feature status is reader-only experimental; no Inkling model support claim.

## Next task

**P1.48 — implement a standalone source-backed Q5_K decoder with a compiled C transcription oracle and malformed-input tests.** Keep model conversion and inference gated.
