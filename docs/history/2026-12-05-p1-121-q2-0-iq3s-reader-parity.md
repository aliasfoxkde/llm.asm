# P1.121 IQ3_S Q2_0 reader parity

- **Date:** 2026-12-05
- **Status:** complete for generic-reader payload parity only.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, pinned size 11,425,259,648 bytes and SHA256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- **Result:** all three Q2_0 tensors (286,654,464 payload bytes) matched bit-for-bit through `GGUF.read_f32` and the compiled upstream-formula oracle. Ranged payloads were streamed in bounded chunks and not persisted. Combined with P1.120, both pinned artifacts now pass actual and generic-reader parity for all 704 tensor records.
- **Source contract:** the pinned upstream block is 64 values / 18 bytes (`QK2_0=64`); the explicit group override prevents alignment gaps from being mistaken for a block-size signal.
- **Verification:** `python3 scripts/test_q2_0_upstream_oracle.py` — 3 passed; `python3 scripts/test_audit_inkling_quant_coverage.py` — 4 passed; `python3 scripts/test_gguf_float_read.py` — 6 passed; `make docs-check` — passed.
- **Evidence:** [per-tensor hashes](evidence/2026-12-05-p1-121-q2-0-iq3s-reader-parity.json), [updated quant coverage](evidence/2026-12-05-p1-90-quant-coverage-refresh.json), [regression output](evidence/2026-12-05-p1-121-q2-0-regression.txt), [verifier](../../scripts/verify_q2_0_iq3xxs_inventory.py), [pinned upstream block](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-common.h#L2416-L2426), [pinned upstream dequantization](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L2795-L2822).
- **Limitations:** this only validates decoded tensor values. `llm.asm` still has no Inkling conversion, model loading, inference, adapter application, or quality/performance result. The Qwen3-only converter assertion remains.

## Next

P1.122: define and test an exact metadata-only mapping from every pinned tensor record to its source loader/runtime role. P1.61 remains blocked by T5500 network reachability; P0.7 and P0.10 GPU safety gates remain closed.
