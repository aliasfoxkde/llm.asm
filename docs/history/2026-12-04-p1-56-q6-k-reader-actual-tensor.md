# P1.56 actual Q6_K generic-reader parity

- **Date:** 2026-12-04
- **Status:** complete for one actual Q6_K tensor.
- **Tensor:** `blk.1.attn_k.weight`, shape `[2304, 1024]`, 1,935,360 bytes, immutable artifact revision `f0da1097633dd7c2f5733e4077cff861be122245`.
- The verifier fetched the exact HTTP byte range, checked status and Content-Range, and decoded it through `GGUF.read_f32`. The payload hash and reader F32 hash match P1.53's hash-only evidence, which had bitwise parity with the compiled C source transcription.

## Verification

- `python3 scripts/test_verify_q6_k_reader_actual_tensor.py` — 1 test passed; mismatched inventory/evidence is rejected before network access.
- Actual reader verification — PASS; payload SHA-256 `6e7f77bf77b443255c5fca0e62c0bef486650f4a6ce349b68b103a32d1d4e42d`, decoded F32 SHA-256 `60f901504c5309210cb0136b6d0956302706a75729d7e2717f6a347e44052130`.
- Only hashes and metadata are retained; payload remains transient.

## Limits and next task

This validates the generic Q6_K reader on one tensor, not conversion, architecture compatibility, inference, quality, performance or GPU execution. **P1.57** checks all 49 actual Q6_K tensors through the generic reader with bounded per-tensor memory.
