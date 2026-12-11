# P1.25 — GGUF F32/BF16 conversion contract tests

- **Date:** 2026-12-04
- **Task ID:** P1.25
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Exercise the existing GGUF F32/BF16/F16 readers with synthetic bytes and exact bit-pattern assertions. No production model, payload, exporter behavior change, inference, GPU, or benchmark.

## Result

Added [`scripts/test_gguf_float_read.py`](../../scripts/test_gguf_float_read.py). Tests prove F32 little-endian identity including signed zero, BF16 widening by placing the source 16-bit word in the high half of the F32 representation (including a subnormal), and F16 conversion on known values. The tests exercise the existing `GGUF.read_f32` branches directly; no new conversion implementation was introduced.

## Validation

- `python3 scripts/test_gguf_float_read.py` — 3 tests passed.
- `python3 -m py_compile scripts/test_gguf_float_read.py` — passed.
- Test SHA-256: `bd70b79ae908f8d11da4d49ff2a3c000b0349c77bba4103e7c64fe371ef8282e`.

## Limits and next task

These are decoder unit tests only; they do not validate Inkling tensor payloads, model conversion, quantization quality, or runtime support. Next P1.26 should pin the exact upstream GGML Q8_0 source block definition and implement/test only a synthetic Q8_0-to-F32 decoder, with row/order and malformed-length coverage. Do not integrate Inkling export or run inference.
