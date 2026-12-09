# P1.28 — GGML Q8_0 to split-row Q8_0 repacking

- **Date:** 2026-12-04
- **Task ID:** P1.28
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Implement a pure byte-layout transformation from GGML interleaved Q8_0 blocks to the existing project split-row Q8_0 layout. Synthetic vectors only; no `.asmbin` file, model payload, exporter integration, inference, GPU, or benchmark.

## Implementation

Added [`scripts/repack_gguf_q8_0.py`](../../scripts/repack_gguf_q8_0.py). For each row it preserves all 32-value signed code blocks, moves each exact two-byte FP16 scale into the project's trailing scale array, and validates row width and payload length. It does not alter quantized values or scale bits and is not called by the model converter.

The target layout is the existing project Q8 split-row format documented in [`scripts/export_weights.py`](../../scripts/export_weights.py) and the [Q8 matmul layout](../../shared/matmul.asm). The source interleaving is the pinned GGML Q8_0 format documented in [P1.26](2026-12-04-p1-26-gguf-q8-decoder.md).

## Validation

- `python3 scripts/test_repack_gguf_q8_0.py` — 3 tests passed: two blocks in one row, multiple rows, exact signed code/scale arrangement and reconstructed float32 values, plus invalid dimensions/payload lengths.
- `python3 -m py_compile scripts/repack_gguf_q8_0.py scripts/test_repack_gguf_q8_0.py` — passed.
- No model or GPU was used.

## Limits and next task

This proves the standalone row transformation only. It does not verify `.asmbin` file construction, tensor orientation/name mapping, or Inkling quality/runtime behavior. Next P1.29 should verify the repacked row using the existing project split-Q8 decoder/matmul fixture before wiring any conversion into an exporter.
