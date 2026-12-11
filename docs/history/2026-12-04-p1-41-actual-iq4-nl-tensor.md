# P1.41 actual IQ4_NL tensor parity

- **Date:** 2026-12-04
- **Status:** complete for one actual model tensor; other IQ4_NL records remain untested.
- **Tensor:** `blk.2.ffn_down_exps.weight`, shape `[1152, 2304, 128]`, GGML type ID 20, 191,102,976 bytes.
- **Artifact:** the immutable `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` revision and GGUF file pinned in the model manifest. Its full-file SHA-256 was previously rechecked against the manifest on T5500 in P1.31. This run fetched only the exact byte range recorded in [machine-readable evidence](evidence/2026-12-04-p1-41-actual-iq4-nl-tensor.json).

The configured T5500 SSH alias failed DNS resolution in this session. The same exact tensor byte range was obtained from the immutable public artifact revision with HTTP 206 and a matching `Content-Range`; the 191 MB slice was kept only in `/tmp`. The verifier processed 10,616,832 blocks in 233,016-block chunks. Python and the compiled C transcription produced bitwise-identical F32 output; evidence retains input and decoded hashes, not tensor data.

## Verification

- `python3 scripts/verify_actual_iq4_nl_tensor.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json /tmp/p1-41-blk2-ffn-down-exps.iq4_nl.payload blk.2.ffn_down_exps.weight --out /tmp/p1-41-iq4-nl-actual-result.json` — PASS, 191,102,976 bytes / 10,616,832 blocks.
- `python3 scripts/test_verify_actual_iq4_nl_tensor.py` — 3 tests passed.

## Limits and next task

This validates one tensor only. The C oracle is a source transcription, not the complete upstream translation unit. No conversion, inference, benchmarking, GPU operation, or model runtime support is claimed. **P1.42** will validate the remaining 20 actual IQ4_NL tensors in bounded chunks and retain hashes/metadata only.
