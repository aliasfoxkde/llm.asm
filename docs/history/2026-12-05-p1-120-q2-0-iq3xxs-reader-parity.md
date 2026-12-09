# P1.120 IQ3_XXS Q2_0 reader parity

- **Date:** 2026-12-05
- **Status:** complete for generic-reader payload parity only.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, pinned size 10,608,205,952 bytes and SHA256 `f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea`.
- **Result:** all six Q2_0 tensors (573,308,928 payload bytes) matched bit-for-bit through `GGUF.read_f32` and a compiled C formula transcription of pinned upstream `dequantize_row_q2_0`. Payload and decoded-F32 hashes are recorded per tensor; source payloads were streamed in bounded immutable-revision HTTP ranges and not retained.
- **Source contract:** pinned `ggml-common.h` defines `QK2_0=64` and an 18-byte block; pinned `ggml-quants.c` extracts four packed 2-bit values per byte and maps codes to `(q - 1) * fp16_scale`. This is the source-backed group size used by the verifier.
- **Bug fixed:** the prior reader guessed between 64- and 128-element blocks using tensor byte gaps. Alignment padding can make both candidates plausible, which silently selected the wrong layout. The reader now rejects ambiguous inference and accepts explicit source-backed `q2_group` metadata. Synthetic coverage exercises 64/128 groups, all packed values, a subnormal scale, invalid layout, and the ambiguous case.
- **Verification:** `python3 scripts/test_q2_0_upstream_oracle.py` — 3 passed; `python3 scripts/test_audit_inkling_quant_coverage.py` — 4 passed; `python3 scripts/test_gguf_float_read.py` — 6 passed; `make docs-check` — passed.
- **Evidence:** [per-tensor hashes](evidence/2026-12-05-p1-120-q2-0-iq3xxs-reader-parity.json), [coverage refresh](evidence/2026-12-05-p1-90-quant-coverage-refresh.json), [C oracle](../../scripts/reference/q2_0_upstream_oracle.c), [verifier](../../scripts/verify_q2_0_iq3xxs_inventory.py).
- **Limitations:** the three Q2_0 tensors in the IQ3_S artifact still need reader parity. No Inkling converter, inference, adapter path, model-quality result, or performance benchmark is established. The Qwen3-only converter assertion remains unchanged.

Pinned upstream references: [block definition](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-common.h#L2416-L2426), [dequantization](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L2795-L2822).

## Next

P1.121: run the same bounded parity validation on the IQ3_S artifact's three Q2_0 tensors. P1.61 remains blocked until T5500 connectivity returns. Do not loosen P0.7/P0.10 GPU gates.
