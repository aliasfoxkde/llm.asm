# P1.53 actual Q6_K tensor parity

- **Date:** 2026-12-04
- **Status:** complete for one actual Q6_K tensor; 48 others remain.
- **Tensor:** `blk.1.attn_k.weight`, shape `[2304, 1024]`, type ID 14, 1,935,360 bytes.
- **Artifact:** immutable IQ3_S GGUF revision pinned in the model manifest; exact range and hashes are in [evidence](evidence/2026-12-04-p1-53-actual-q6-k-tensor.json).

Fetched the exact range with HTTP 206 and validated the Content-Range against the pinned file size. The verifier compared all 9,216 blocks with the compiled C transcription in bounded chunks; decoded F32 values matched bitwise. The payload remained only in `/tmp`.

## Verification

- `python3 scripts/test_verify_actual_q6_k_tensor.py` — 3 tests passed.
- Actual tensor verifier — PASS, 1,935,360 bytes / 9,216 blocks.

## Limits and next task

Only one of 49 tensors is covered. No conversion, inference, benchmark, or GPU activity was performed. **P1.54** validates the remaining 48 actual Q6_K tensors sequentially, retaining hashes and metadata only.
