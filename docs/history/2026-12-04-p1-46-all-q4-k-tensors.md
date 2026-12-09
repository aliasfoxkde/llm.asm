# P1.46 all actual Q4_K tensor parity

- **Date:** 2026-12-04
- **Status:** complete for every Q4_K tensor in the pinned Inkling GGUF.
- **Artifact:** immutable IQ3_S GGUF revision and source hash are recorded in [machine-readable evidence](evidence/2026-12-04-p1-46-all-q4-k-tensors.json).

P1.45 already verified `blk.0.attn_q.weight`. This task streamed the remaining 21 exact tensor ranges from the immutable artifact with HTTP 206 and matching Content-Range headers. The 21 tensors total 70,336,512 bytes. Each was decoded in bounded blocks and compared to the compiled C transcription; all blocks matched bitwise. Combined with P1.45, the complete Q4_K inventory is 22/22 tensors and 74,317,824 bytes. Only per-tensor hashes/metadata were retained; payloads were not stored locally or in the repository by the P1.46 range pass.

T5500 SSH remained unavailable because the configured hostname did not resolve. This is artifact-format validation, not a target-hardware benchmark.

## Verification

- `python3 scripts/verify_actual_q4_k_inventory.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json --exclude blk.0.attn_q.weight --out /tmp/p1-46-q4-k-remaining-result.json` — PASS, 21 tensors / 70,336,512 bytes.
- `python3 scripts/test_verify_actual_q4_k_inventory.py` — 3 tests passed.
- Machine-readable evidence combines all 21 records with P1.45’s first tensor: 22/22 parity.

## Limits and next task

This verifies decoding only. Q4_K remains standalone and is not wired to the reusable GGUF reader. No model inference, quality/performance result, or GPU work was performed. **P1.47** will integrate Q4_K into the generic tensor reader with synthetic and malformed-input tests while retaining the model architecture gate.
