# P1.42 all actual IQ4_NL tensor parity

- **Date:** 2026-12-04
- **Status:** complete for every IQ4_NL tensor in the pinned Inkling GGUF.
- **Artifact:** immutable model revision and file SHA recorded in [P1.41/P1.42 evidence](evidence/2026-12-04-p1-42-all-iq4-nl-tensors.json).

P1.41 already verified `blk.2.ffn_down_exps.weight`. This task streamed the remaining 20 IQ4_NL tensor ranges sequentially from the immutable artifact, checking HTTP 206 and each exact `Content-Range`. Each 191,102,976-byte tensor was decoded in 233,016-block chunks and compared value-by-value against the compiled C transcription. All 20 passed; together with P1.41, all 21 IQ4_NL tensors passed across 4,013,162,496 bytes. Payloads were never retained in the repository or local filesystem by the P1.42 range pass; only per-tensor input/output hashes and metadata were written.

The configured T5500 SSH alias still failed DNS resolution. This is source-artifact validation, not a benchmark run on either target system.

## Verification

- `python3 scripts/verify_actual_iq4_nl_inventory.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json --exclude blk.2.ffn_down_exps.weight --out /tmp/p1-42-iq4-nl-remaining-result.json` — PASS, 20 tensors / 3,822,059,520 bytes.
- `python3 scripts/test_verify_actual_iq4_nl_inventory.py` — 3 tests passed.
- Machine-readable evidence contains all 20 per-tensor hashes and confirms P1.41’s first tensor, for 21/21 total.

## Limits and next task

This validates decoding only; no decoder was wired into the project converter and no model inference/quality/performance or GPU work was performed. **P1.43** will integrate the verified IQ4_NL block decoder into a reusable GGUF reader path while retaining the explicit architecture/runtime gate.
