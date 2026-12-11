# P1.50 all actual Q5_K tensor parity

- **Date:** 2026-12-04
- **Status:** complete for every Q5_K tensor in the pinned Inkling GGUF.
- **Artifact:** immutable IQ3_S GGUF revision and file hash are recorded in [machine-readable evidence](evidence/2026-12-04-p1-50-all-q5-k-tensors.json).

P1.49 already verified `blk.0.attn_k.weight`. This task streamed the remaining 28 exact ranges sequentially, checking HTTP 206 and Content-Range before decoding. The tensors total 414,120,960 bytes. Each was compared blockwise to the compiled C transcription; all passed bitwise. Together with P1.49, all 29 tensors and 415,742,976 bytes are verified. Only per-tensor hashes and metadata are retained, including the largest `output.weight` tensor; no payload range was saved by this pass.

T5500 SSH remained unavailable because its configured hostname failed DNS resolution. This is artifact-format validation, not a target-system benchmark.

## Verification

- `python3 scripts/verify_actual_q5_k_inventory.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json --exclude blk.0.attn_k.weight --out /tmp/p1-50-q5-k-remaining-result.json` — PASS, 28 tensors / 414,120,960 bytes.
- `python3 scripts/test_verify_actual_q5_k_inventory.py` — 3 tests passed.
- Machine-readable evidence combines all 28 ranges with P1.49: 29/29 parity.

## Limits and next task

This proves decoding only; Q5_K is not wired into generic reader/conversion. No inference, quality/performance result, or GPU work was performed. **P1.51** will integrate Q5_K into `GGUF.read_f32` while keeping the model architecture gate.
