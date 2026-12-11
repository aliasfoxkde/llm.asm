# P1.55 Q6_K generic reader integration

- **Date:** 2026-12-04
- **Status:** complete for experimental generic GGUF tensor reads.
- `GGUF.read_f32` now recognizes GGML type ID 14 and calls the source-backed Q6_K decoder. It verifies block alignment, declared payload length, short reads, and up to 63 bytes of GGUF tensor-alignment padding.
- Converter architecture gates are unchanged; this does not claim Inkling conversion or full inference support.

## Verification

- `python3 scripts/test_gguf_q6_k_reader.py` — 3 tests passed: zero block, alignment gap, malformed shape/length/truncation.
- Existing Q5_K, Q4_K, and IQ4_NL reader tests — 3 each passed.
- `make docs-check` — passed.

**Next:** P1.56 compares generic-reader output with P1.53's compiled-oracle hash for an actual pinned tensor.
