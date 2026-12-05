# P1.63 actual IQ3_S tensor parity

- **Date:** 2026-12-04
- **Status:** complete for direct generic block decoding and compiled-oracle parity; no reader or model-runtime support claim.
- **Artifact:** official `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` revision `f0da1097633dd7c2f5733e4077cff861be122245`, file `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, pinned size 11,425,259,648 bytes and pinned SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`. The whole-file digest was not recomputed; the immutable source revision and advertised byte size were checked with HTTP range responses.
- **Result:** all four source inventory tensors (`blk.9`, `blk.10`, `blk.15`, and `blk.21.ffn_gate_up_exps.weight`) were fetched sequentially in HTTP 206 byte ranges. Each tensor is 291,962,880 bytes / 2,654,208 IQ3_S blocks; total streamed payload was 1,167,851,520 bytes. Every bounded chunk decoded with `scripts/gguf_iq3_s.py` matched the compiled pinned-source C oracle bitwise. `Content-Range`, absolute/relative offsets, GGUF byte sizes, and exact stream lengths were checked.
- **Retention:** only per-tensor payload hashes, decoded F32 hashes, metadata and raw progress lines are stored. No model payload was written to disk or Git.
- **Validation:** `python3 scripts/test_verify_actual_iq3_s_inventory.py` — 3 passed (chunked oracle parity, type/shape/size/truncation checks, and range/content-range validation); `py_compile` passed.
- **Limits:** this validates IQ3_S decoding only. No generic reader/converter integration, Inkling model loading/inference, adapter, quality evaluation, performance benchmark or GPU operation was performed.

## Evidence

See the [machine-readable result](evidence/2026-12-04-p1-63-actual-iq3-s-tensors.json), [raw progress log](evidence/2026-12-04-p1-63-actual-iq3-s-tensors.txt), [verifier test output](evidence/2026-12-04-p1-63-actual-iq3-s-verifier-tests.txt), and [source inventory](evidence/2026-12-04-t5500-inkling-iq3s-tensors.json).

## Next atomic task

**P1.64 — integrate IQ3_S into the generic GGUF tensor reader, preserving existing layout/alignment/truncation behavior and converter architecture guards.** Add focused synthetic compatibility tests; keep actual-tensor reader parity as a separate task.
