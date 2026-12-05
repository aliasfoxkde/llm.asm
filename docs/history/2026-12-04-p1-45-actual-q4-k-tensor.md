# P1.45 actual Q4_K tensor parity

- **Date:** 2026-12-04
- **Status:** complete for one actual Q4_K tensor; 21 other tensors remain.
- **Tensor:** `blk.0.attn_q.weight`, shape `[2304, 3072]`, type ID 12, 3,981,312 bytes.
- **Artifact:** immutable IQ3_S GGUF revision pinned in the model manifest; exact HTTP Content-Range and source hash are in [evidence](evidence/2026-12-04-p1-45-actual-q4-k-tensor.json).

The configured T5500 alias failed DNS resolution. The exact range was fetched from the immutable public artifact with HTTP 206 and checked against the pinned GGUF file size. The verifier compared all 27,648 blocks to the compiled C transcription in chunks; Python and C F32 values matched bitwise. The slice remained only in `/tmp`, and the committed artifact contains hashes and metadata only.

## Verification

- `python3 scripts/test_verify_actual_q4_k_tensor.py` — 3 tests passed.
- `python3 scripts/verify_actual_q4_k_tensor.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json /tmp/p1-45-blk0-attn-q.q4_k.payload blk.0.attn_q.weight --out /tmp/p1-45-q4-k-actual-result.json` — PASS, 3,981,312 bytes / 27,648 blocks.

## Limits and next task

No converter integration, inference, quality/performance result, or GPU activity. **P1.46** will validate the remaining 21 actual Q4_K tensors in sequential bounded ranges and retain hashes only.
