# P1.34 — All actual Inkling Q8_0 tensor decoder parity

- **Date:** 2026-12-04
- **Task ID:** P1.34
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Compare every Q8_0 tensor payload in the pinned IQ3_S GGUF with the Python reader and compiled C oracle. Payload slices were temporary; no inference, GPU, or benchmark.

## Result

Extracted the 11 Q8_0 tensor payloads sequentially from the T5500 model file into `/tmp` (42,614,784 bytes total, excluding GGUF alignment padding). [`scripts/verify_gguf_q8_inventory.py`](../../scripts/verify_gguf_q8_inventory.py) checked all shapes/block counts, decoded each tensor in Python and C, and required bitwise-equal F32 outputs. All 11 passed across 40,108,032 values. The model file SHA-256 was rechecked during P1.31 and matched the pinned artifact. No tensor bytes were retained in the repository.

The [machine-readable result](evidence/2026-12-04-p1-34-all-q8-c-parity.json) stores each tensor name/shape/offset and payload/decoded hashes only. Concatenated temporary payload bundle SHA-256: `c39600061425d320ec8449f8d1fb96b7e3e46ae3485217cfa7d1a244dd8e51ea`.

## Validation

- `python3 scripts/test_verify_gguf_q8_inventory.py` — 2 synthetic tests passed, including compiled C parity and truncated/trailing bundle rejection.
- `python3 scripts/verify_gguf_q8_inventory.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json /tmp/p1-34-all-q8.gguf.payloads --out docs/history/evidence/2026-12-04-p1-34-all-q8-c-parity.json` — passed, 11 tensors / 42,614,784 payload bytes.
- Verifier SHA-256: `755f885718b02f5e32685fdd52925c1d9ca8e3f35c5c8c28fc170ff415ed2c7b`; tests SHA-256: `9fadfc4bf696fcd6efb9c095ece73473a67596940cad49143a17ec7d80868802`; result SHA-256: `5938ea4b04e1789282a07b17fa2c4a0670e71d534ea692d9651719ef1f19f4cc`.

## Limits and next task

This establishes Q8_0 decoder parity for all occurrences in this artifact and one production matmul row. It does not decode the other 12 source types, map all tensors to Inkling runtime roles, or establish full model support. Next P1.35 should consolidate a source-type conversion readiness matrix and keep the unimplemented decoder families explicitly gated; do not start IQ3_S or model-runtime kernels.
