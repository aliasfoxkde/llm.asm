# P1.26 — Synthetic GGML Q8_0 source decoder

- **Date:** 2026-12-04
- **Task ID:** P1.26
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Add an upstream-defined GGML Q8_0-to-F32 reader branch with synthetic byte tests and metadata-only shape/length checks. No Inkling tensor payload was read, no `.asmbin` conversion/export was run, and no inference/GPU/benchmark was performed.

## Pinned format contract

The source is `ggml-org/llama.cpp` commit `171527522610996f5f0acf12334e185156ca8f44`, the same pinned runtime source used for the Inkling reference fixtures. Its [`block_q8_0` definition](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-common.h#L2524-L2534) specifies 32 signed 8-bit quant values preceded by one 16-bit half scale, for 34 bytes per block. Its [`dequantize_row_q8_0`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L2951-L2969) converts the scale to F32 and computes `q * d` in source order.

## Implementation and validation

Added GGML type 8 handling to `GGUF.read_f32` in [`scripts/gguf_q2_to_asmbin.py`](../../scripts/gguf_q2_to_asmbin.py). It checks element count divisible by 32, validates block bytes allowing only container alignment padding, rejects truncated reads, decodes the little-endian FP16 scale and signed int8 values, and returns the source shape. This is a decoder only; the existing main converter remains Qwen3-only.

Extended [`scripts/test_gguf_float_read.py`](../../scripts/test_gguf_float_read.py) with known signed values, multiple blocks/row ordering, and invalid shape, short/oversized byte lengths and truncated input.

- `python3 scripts/test_gguf_float_read.py` — 6 tests passed.
- `python3 -m py_compile scripts/gguf_q2_to_asmbin.py scripts/test_gguf_float_read.py` — passed.
- `python3 scripts/check_gguf_q8_layout.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json --out docs/history/evidence/2026-12-04-p1-26-inkling-q8-layout.json` — all 11 Q8_0 descriptors have element counts divisible by 32 and byte lengths consistent with 34-byte blocks plus GGUF alignment padding. The [layout summary](evidence/2026-12-04-p1-26-inkling-q8-layout.json) is 46f2bbd4bf94022b0683aea367b663d8cb15be81e17eaf2b595a817500fe3642; checker SHA-256: `494f6986b9c16ac58959e4d290d4e8b8f2765b41bba94881f0fc3a323bf66916`.
- Converter SHA-256: `fa1ab358df6accda0f5958b3c6556063efa240a589741e12fd9bc05e8dbc9d9d`; test SHA-256: `688e16369d55604a11771c2144579e2ac57656e8e3fd5a26ada461d6e92907c8`.

## Limits and next task

The tests use synthetic data; no decoded values were compared with an executed upstream binary. This does not establish Q8_0-to-project-Q8 repacking, quality, architecture mapping, or Inkling inference. Next P1.27 should add an independent decoder oracle comparison for synthetic Q8_0 blocks, using the pinned C implementation (or a tiny compiled C fixture), before exposing Q8_0 conversion to an exporter.
