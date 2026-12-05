# P1.49 actual Q5_K tensor parity

- **Date:** 2026-12-04
- **Status:** complete for one actual Q5_K tensor; 28 other tensors remain.
- **Tensor:** `blk.0.attn_k.weight`, shape `[2304, 1024]`, type ID 13, 1,622,016 bytes.
- **Artifact:** immutable IQ3_S GGUF revision and pinned hash in the model manifest; range metadata is in [evidence](evidence/2026-12-04-p1-49-actual-q5-k-tensor.json).

Fetched the exact tensor byte range with HTTP 206 and checked its Content-Range against the pinned file size. The bounded verifier compared all 9,216 blocks to the compiled C transcription; Python and C F32 outputs matched bitwise. The payload remained only in `/tmp`.

## Verification

- `python3 scripts/test_verify_actual_q5_k_tensor.py` — 3 tests passed.
- Actual tensor verifier — PASS, 1,622,016 bytes / 9,216 blocks.

## Limits and next task

Only one of 29 actual Q5_K tensors has been checked. No conversion, inference, benchmark, or GPU work was performed. **P1.50** validates the remaining 28 tensors with sequential bounded ranges and hash-only evidence.
